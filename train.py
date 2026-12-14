"""
Train speculator for speculative refinement.

Training steps = num_convs * windows_per_conv / grad_accum.

To run on 8 GPUs:
$ torchrun --standalone --nproc_per_node=8 train.py
"""

import json
import math
import os
import random
import time
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.attention.flex_attention import create_block_mask
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from deepspec.modeling.dspark.common import extract_context_feature
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
from model import Speculator

# -----------------------------------------------------------------------------
# config

# I/O
out_dir = "out"
log_interval = 50
save_interval = 20000
# logging
wandb_log = True
wandb_project = "speculator"
wandb_run_name = "speculator-50k"
# model
COND_LAYER = 30 # layer of target hidden state to condition on
LAYERS = [1, 9, 17, 25, 33] # for draft backbone
BLOCK = 7 # draft block size
d_model = 4096
n_head = 32
dropout = 0.0
TARGET_ID = "Qwen/Qwen3-8B"
# DRAFT_ID = "fvliang/Qwen3-8B-MDFlash"
DRAFT_ID = "checkpoints/mdflash"
# data
DATA_PATH = "data/nemotron/data.jsonl"
max_length = 4096 # maximum tokens per conversation
windows_per_conv = 64
tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
# optimizer
learning_rate = 1e-4
weight_decay = 0.01
grad_clip = 1.0
grad_accum = 16
warmup_ratio = 0.04
num_steps = 200000
warmup_steps = max(1, round(num_steps * warmup_ratio))
# system
device = "cuda"
dtype = torch.bfloat16
seed = 42

# -----------------------------------------------------------------------------
# ddp setup

ddp = int(os.environ.get('RANK', -1)) != -1
grad_accum_per_gpu = grad_accum
if ddp:
    init_process_group(backend='nccl')
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0
    seed_offset = ddp_rank
    assert grad_accum % ddp_world_size == 0
    grad_accum_per_gpu = grad_accum // ddp_world_size
else:
    master_process = True
    seed_offset = 0
    ddp_rank = 0
    ddp_world_size = 1

if master_process:
    os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(seed + seed_offset)
rng = random.Random(seed + seed_offset) 

if wandb_log and master_process:
    wandb_run = wandb.init(project=wandb_project, name=wandb_run_name)

# -----------------------------------------------------------------------------
# Functions for generating training examples

def encode_convs(convs_jsonl, tokenizer, maxlen):
    """ Encode conversations into token IDs """
    convs = []
    with open(convs_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            conv_jsonl = json.loads(line)
            conv_jsonl = conv_jsonl.get("messages")
            conv = tokenizer.apply_chat_template(conv_jsonl, tokenize=False, add_generation_prompt=False, enable_thinking=False)
            conv = tokenizer.encode(conv, add_special_tokens=False)
            if len(conv) > maxlen:
                conv = conv[:maxlen]
            prompt = conv_jsonl[:-1] # since last message is response
            prompt = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            prompt = tokenizer.encode(prompt, add_special_tokens=False)
            response_idx = len(prompt) # first index of response
            convs.append((conv, response_idx))
    return convs

def get_attention_mask(q_indices, accept_count):
    """
    Creates an attention mask with causal attention up to the end of verification block and bidirectional attention among new draft positions
    - q_indices: absolute indices of queries which are the verification block and new draft positions
    - accept_count: number of accepted draft tokens excluding bonus or replacement
    """
    verification_idx = q_indices[0]
    n_q = len(q_indices)
    n_kv = verification_idx + n_q # context and queries
    draft_idx = accept_count + 1 # relative to verification_idx
    q = torch.arange(n_q, device=device)[:, None] # relative to verification_idx
    kv = torch.arange(n_kv, device=device)[None, :] # absolute kv indices
    mask = (
        (kv < verification_idx) | # attend to all preceding context
        ((q < draft_idx) & (kv <= q + verification_idx)) | # causal attention within verification block
        (q >= draft_idx) # bidirectional attention among new draft positions
    )
    def attn_rule(batch_idx, head_idx, q_idx, kv_idx):
        return mask[q_idx, kv_idx]
    return create_block_mask(attn_rule, B=1, H=None, Q_LEN=n_q, KV_LEN=n_kv, device=device)

def get_window(draft_model, conv, response_idx, rng):
    """ Sample one training window from conversation """
    accept_count = rng.randrange(BLOCK + 1) # randomly select number of accepted draft tokens
    append_count = accept_count + 1 # including bonus or replacement
    verify_idx = rng.randint(response_idx - 1, len(conv) - BLOCK - accept_count - 2) # start of verification block
    draft_spine = torch.tensor(conv[verify_idx:verify_idx + append_count], device=device, dtype=torch.long)[None]
    draft_placeholders = torch.full((1, BLOCK), draft_model.mask_token_id, device=device, dtype=torch.long) # placeholders for new draft positions
    draft_end_idx = verify_idx + accept_count + BLOCK
    q = torch.cat([draft_spine, draft_placeholders], dim=1)
    q_embd = draft_model.embed_tokens(q)
    q_indices = list(range(verify_idx, draft_end_idx + 1))
    all_indices = torch.arange(draft_end_idx + 1, device=device, dtype=torch.long)[None] # all indices up to draft_end_idx
    attn_mask = get_attention_mask(q_indices, accept_count)
    return (verify_idx, accept_count, draft_spine, draft_placeholders, q_embd, q_indices, all_indices, attn_mask)

def backbone(draft_model, all_indices, attn_mask, q_embd, h_target):
    """ Run diffusion backbone """
    h_backbone = draft_model._forward_backbone(position_ids=all_indices, attention_mask=attn_mask, noise_embedding=q_embd, target_hidden_states=h_target)
    h_backbone = h_backbone[:, -BLOCK:] # h for new draft positions
    unrefined_logits = draft_model.compute_logits(h_backbone)
    return h_backbone, unrefined_logits

def refinement(draft_model, h_backbone, unrefined_logits, prev_token):
    """ Run markov refinement initially conditioning on prev_token """
    draft_tokens, draft_logits = draft_model.sample_draft_tokens(unrefined_logits, first_prev_token_ids=prev_token, hidden_states=h_backbone, temperature=1.0)
    draft_probs = torch.softmax(draft_logits.float(), dim=-1).squeeze(0)
    return draft_tokens, draft_probs

@torch.no_grad()
def get_example(target_model, draft_model, conv, response_idx, rng):
    """ Get a training example of (target hidden state at COND_LAYER, target output probabilities) for the verification block """
    verify_idx, accept_count, draft_spine, draft_placeholders, q_embd, q_indices, all_indices, attn_mask = get_window(draft_model, conv, response_idx, rng)
    prefix = torch.tensor(conv[:verify_idx + accept_count + 1], device=device, dtype=torch.long)[None]
    cache = DynamicCache()
    prefill = target_model(input_ids=prefix, past_key_values=cache, use_cache=True, output_hidden_states=True)
    h_target = extract_context_feature(prefill.hidden_states, LAYERS)[:, :verify_idx, :] # for backbone
    del prefill
    bonus_idx = verify_idx + accept_count + 1 # bonus or replacement index
    bonus_token = torch.tensor([conv[bonus_idx]], device=device, dtype=torch.long)
    h_backbone, unrefined_logits = backbone(draft_model, all_indices, attn_mask, q_embd, h_target)
    draft_tokens, draft_probs = refinement(draft_model, h_backbone, unrefined_logits, bonus_token)
    verification_block = torch.cat([bonus_token.unsqueeze(0), draft_tokens], dim=1)
    target_output = target_model(input_ids=verification_block, past_key_values=cache, use_cache=False, output_hidden_states=True)
    target_probs = torch.softmax(target_output.logits.float(), dim=-1).squeeze(0)
    h_target_live = target_output.hidden_states[COND_LAYER].squeeze(0).detach() # live hidden state for speculative refinement
    return h_target_live.to(dtype), target_probs.detach() # model learns to predict target_probs from h_target_live

# -----------------------------------------------------------------------------
# Functions for loss and learning rate

def get_loss(speculator_model, h_target_live, p, rms_norm, lm_head):
    """
    Get training loss for speculator model
    - p: target output probabilities
    """
    with torch.autocast(device_type="cuda", dtype=dtype):
        logits = lm_head(rms_norm(speculator_model(h_target_live))) # apply target's frozen RMS norm and lm head
    p_pred = F.softmax(logits.float(), dim=-1)
    l1 = (p_pred - p.float()).abs().sum(dim=-1)
    loss = l1.mean()
    return loss

def get_lr(it, max_lr, num_steps, warmup_steps):
    """ Get learning rate (cosine decay with linear warmup) """
    if it <= warmup_steps:
        return max_lr * it / warmup_steps
    return max_lr * 0.5 * (1 + math.cos(math.pi * (it - warmup_steps) / max(1, num_steps - warmup_steps)))

def main():
    convs = encode_convs(DATA_PATH, tokenizer, max_length)
    assert all(len(conv) - response_idx >= 256 for conv, response_idx in convs), "Conversations must have at least 256 response tokens for training"
    target_model = AutoModelForCausalLM.from_pretrained(TARGET_ID, dtype=dtype, attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    target_norm = target_model.model.norm
    target_lm_head = target_model.get_output_embeddings()
    vocab_size = target_lm_head.weight.shape[0]
    assert target_model.config.num_hidden_layers == 36
    assert target_model.config.hidden_size == 4096
    # from modelscope import snapshot_download
    # draft_path = snapshot_download(DRAFT_ID)
    draft_model = Qwen3DSparkModel.from_pretrained(DRAFT_ID, dtype=dtype, attn_implementation="flex_attention").to(device).eval().requires_grad_(False)
    speculator_model = Speculator(d_model, n_head, dropout).to(device).train()
    optimizer = torch.optim.AdamW(speculator_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if ddp:
        speculator_model = DDP(speculator_model, device_ids=[ddp_local_rank], broadcast_buffers=False)
    raw_model = speculator_model.module if ddp else speculator_model
    
    # -----------------------------------------------------------------------------
    # Training loop

    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    t0 = time.time()
    for step in range(1, num_steps + 1):

        lr = get_lr(step, learning_rate, num_steps, warmup_steps) # learning rate for this iteration
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        
        for micro_step in range(grad_accum_per_gpu):
            global_micro_step = (step - 1) * grad_accum + ddp_rank * grad_accum_per_gpu + micro_step # unique global micro-step index
            conv, response_idx = convs[(global_micro_step // windows_per_conv) % len(convs)]
            h_target_live, target_probs = get_example(target_model, draft_model, conv, response_idx, rng)
            sync = not ddp or micro_step == grad_accum_per_gpu - 1
            with nullcontext() if sync else speculator_model.no_sync():
                loss = get_loss(speculator_model, h_target_live, target_probs, target_norm, target_lm_head)
                (loss / grad_accum_per_gpu).backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(speculator_model.parameters(), grad_clip) 
        optimizer.step() 
        optimizer.zero_grad(set_to_none=True)

        # logging
        if step % log_interval == 0 or step == num_steps:
            loss_sum = torch.tensor(loss_sum, device=device, dtype=torch.float64)
            if ddp:
                torch.distributed.all_reduce(loss_sum, op=torch.distributed.ReduceOp.SUM)
            if master_process:
                interval_steps = step % log_interval or log_interval
                avg_loss = loss_sum.item() / (interval_steps * grad_accum)
                t1 = time.time()
                dt = (t1 - t0) / 3600
                eta = dt / step * (num_steps - step)
                print(f"step {step}/{num_steps}: loss {avg_loss:.4f}, elapsed={dt:.2f}h, ETA={eta:.2f}h", flush=True)
                if wandb_log:
                    wandb_run.log({
                        "step": step,
                        "loss": avg_loss,
                        "conversations_processed": step * grad_accum / windows_per_conv,
                        "elapsed_hrs": dt,
                        "eta_hrs": eta
                    }, step=step)
            loss_sum = 0.0
        
        # save checkpoint
        if master_process and (step % save_interval == 0 or step == num_steps):
            ckpt = os.path.join(out_dir, f"step_{step}")
            os.makedirs(ckpt, exist_ok=True)
            torch.save({
                "model": raw_model.state_dict(),
                "vocab_size": vocab_size,
                "target_hidden_size": target_model.config.hidden_size,
                "target_layer": COND_LAYER,
                "hidden_size": d_model,
                "mlp_width": 2 * d_model,
                "target": TARGET_ID,
                "draft": DRAFT_ID,
                "block": BLOCK,
                "step": step,
            }, os.path.join(ckpt, "speculator.pt"))
            print(f"Saved {ckpt}")
    
    if master_process and wandb_log:
        wandb_run.finish()

    if ddp:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()

if __name__ == "__main__":
    main()
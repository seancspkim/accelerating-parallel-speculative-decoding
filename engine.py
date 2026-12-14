"""
Engine for inference of parallel speculative decoding.
"""

import argparse
import time
import torch
from transformers import AutoTokenizer, StaticCache
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
from modeling_qwen3 import Qwen3ForCausalLM
from model import AcceleratedPSD, Speculator, BLOCK
from psd import PSD
from torch.profiler import record_function

dtype = torch.bfloat16
TARGET_ID = "Qwen/Qwen3-8B"
DRAFT_ID = "checkpoints/mdflash"
SPECULATOR_PATH = "checkpoints/psd_speculator/speculator.pt"
maxlen = 2048 # max length of response

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--accelerated", action="store_true")
    return p.parse_args()

def encode(tokenizer, prompt):
    """ Encode prompt into token IDs """
    conv = [{"role": "user", "content": prompt}]
    conv = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    conv = tokenizer.encode(conv, add_special_tokens=False, return_tensors="pt")
    return conv

def synchronize(model):
    """ Synchronize target and draft devices """
    torch.cuda.synchronize(model.target_device)
    if model.draft_device != model.target_device:
        torch.cuda.synchronize(model.draft_device)

def get_cache(model, required_capacity):
    """ Get kv cache and its captured CUDA graphs """
    # round capacity up to nearest multiple of 512, with minimum of 1024 (so that prompts of similar length can reuse the same cache)
    capacity = max(1024, ((required_capacity + 511) // 512) * 512)
    synchronize(model)

    # if the active cache is already of the required capacity, reset its state and reuse it
    if model.target_cache is not None and model.target_cache_capacity == capacity:
        model.target_cache.reset()
        return model.target_cache
    
    # maintain a dictionary of previously used caches and their associated CUDA graph states, indexed by capacity
    if not hasattr(model, "_capacity_states"):
        model._capacity_states = {}

    # store the current state of the active cache before switching
    if model.target_cache is not None:
        model._capacity_states[model.target_cache_capacity] = {
            k: v for k, v in vars(model).items()
            if k.startswith("static_") or k in (
                "target_cache", "target_cache_capacity",
                "target_graph", "draft_graph",
                "speculator_graph", "fallback_graph",
                "cached_context_len", "h_target_live_src",
            )
        }

    # look for a previously saved state with the required capacity and restore it from the dictionary if found
    state = model._capacity_states.pop(capacity, None)
    if state is not None:
        for k, v in state.items():
            setattr(model, k, v)
        model.target_cache.reset()
    else:
        # else, record new cache capacity with new kv cache and reset CUDA graphs
        model.target_graph = None
        model.draft_graph = None
        if hasattr(model, "speculator_graph"):
            model.speculator_graph = None
        model.fallback_graph = None
        model.target_cache_capacity = capacity
        model.target_cache = StaticCache(
            config=model.target_model.config,
            max_cache_len=capacity,
        )

    return model.target_cache

@torch.inference_mode()
def generate(model, prompt, maxlen, stats=None):
    """ Generate response with parallel speculative decoding """
    prompt = prompt.to(model.target_device)
    promptlen = prompt.shape[1]
    cache = get_cache(model, promptlen + maxlen + BLOCK + 1)
    end_of_prompt_idx = promptlen - 1
    verification_idx = end_of_prompt_idx
    num_rounds = 0
    num_skipped = 0
    num_accepted = 0
    response_len = 0
    output = prompt.to(model.draft_device)
    eos = False
    eos_token_ids = torch.as_tensor(model.target_model.generation_config.eos_token_id, device=model.draft_device)

    # prefill excluding final token of prompt
    with record_function("prefill_prompt"):
        h_target = model.prefill(model.target_model, prompt[:, :-1], cache).to(model.draft_device)

    # generate first draft
    with record_function("first_draft"):
        cond_token = prompt[:, -1:].to(model.draft_device)
        draft_tokens, draft_probs = model.first_draft(h_target, cond_token, end_of_prompt_idx)
        verification_block = torch.cat([cond_token, draft_tokens], dim=1)

    # stats
    if stats is not None:
        stats["acceptance_lengths"] = []
        stats["proposal_lengths"] = []
        stats["accepted_draft_lengths"] = []
        synchronize(model)
        t_decode = time.perf_counter()

    while response_len < maxlen and not eos:
        # store current verification block
        append_tokens = verification_block

        # one PSD round
        with record_function("psd_round"):
            verification_block, draft_probs, h_target, accept_count, skipped = model.forward(
                cache, verification_idx, verification_block, draft_probs, h_target
            )

        # append accepted draft tokens and bonus/replacement token
        append_tokens = torch.cat([append_tokens[:, 1:accept_count + 1], verification_block[:, :1]], dim=1)

        # update stats
        num_rounds += 1
        num_accepted += accept_count
        num_skipped += int(skipped)
        verification_idx += accept_count + 1

        can_append = maxlen - response_len
        append_tokens = append_tokens[:, :can_append]

        with record_function("eos_check"):
            eos_indices = torch.isin(append_tokens[0], eos_token_ids).nonzero()
            if eos_indices.numel() > 0:
                eos = True
                append_tokens = append_tokens[:, :eos_indices[0].item() + 1]

        # stats
        if stats is not None:
            accepted_draft_length = accept_count
            proposal_length = BLOCK
            acceptance_length = accept_count + 1
            if eos and append_tokens.shape[1] <= accept_count:
                accepted_draft_length = append_tokens.shape[1]
                proposal_length = accepted_draft_length
                acceptance_length = accepted_draft_length
            stats["acceptance_lengths"].append(acceptance_length)
            stats["proposal_lengths"].append(proposal_length)
            stats["accepted_draft_lengths"].append(accepted_draft_length)

        # append tokens to output
        with record_function("output_append"):
            output = torch.cat([output, append_tokens], dim=1)
            response_len += append_tokens.shape[1]

    if stats is not None:
        synchronize(model)
        stats["decoding_time"] = time.perf_counter() - t_decode

    return output, num_rounds, num_skipped, num_accepted

def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
    prompt = encode(tokenizer, args.prompt)
    promptlen = prompt.shape[1]

    target_model = Qwen3ForCausalLM.from_pretrained(TARGET_ID, dtype=dtype, attn_implementation="sdpa").eval().requires_grad_(False)
    draft_model = Qwen3DSparkModel.from_pretrained(DRAFT_ID, dtype=dtype, attn_implementation="flex_attention").eval().requires_grad_(False)

    if args.accelerated:
        speculator_model = Speculator.from_pretrained(SPECULATOR_PATH).eval().requires_grad_(False)
        model = AcceleratedPSD(target_model, draft_model, speculator_model).eval()
    else:
        model = PSD(target_model, draft_model).eval()

    # warmup
    generate(model, prompt, maxlen)
    synchronize(model)

    # generate
    t0 = time.perf_counter()
    output, num_rounds, num_skipped, num_accepted = generate(model, prompt, maxlen)
    synchronize(model)
    dt_generation = time.perf_counter() - t0

    # decode response
    response = output[0, promptlen:].cpu()
    text = tokenizer.decode(response, skip_special_tokens=True)
    print(text)

    # print stats
    print(f"\nGenerated tokens: {response.numel()}, generation time: {dt_generation:.3f}s, throughput: {response.numel() / dt_generation:.2f} tokens/s")
    print(f"Number of SD rounds: {num_rounds}, skipped critical paths: {num_skipped}, accepted draft tokens (excluding bonus/replacement): {num_accepted}")

if __name__ == "__main__":
    main()
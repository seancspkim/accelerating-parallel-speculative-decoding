"""
Inference engine for parallel frameworks.
"""

import math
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
TARGET_ID = "Qwen/Qwen3-8B" # target model HF ID
DRAFT_PATH = "checkpoints/mdflash" # draft model local directory
SPECULATOR_PATH = "checkpoints/psd_speculator/speculator.pt" # speculator module local filepath
max_new_tokens = 512 # maximum response length

def parse_args():
    """Read in command line args."""
    p = argparse.ArgumentParser() # create an ArgumentParser object from argparse module
    # define which args to read
    p.add_argument("--prompt", type=str, required=True) # prompt to respond to
    p.add_argument("--seed", type=int, default=42) 
    p.add_argument("--accelerated", action="store_true") # accelerate it?
    return p.parse_args() # parse_args() reads in the args as specified above

def encode(tokenizer, prompt):
    """Encode prompt into token IDs."""
    # format prompt as a list of one conversation
    conv = [{"role": "user", "content": prompt}]
    # append a marker to signal end of prompt and beginning of response (with thinking disabled)
    conv = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    # encode the prompt + marker into token IDs
    conv = tokenizer.encode(conv, add_special_tokens=False, return_tensors="pt")
    return conv

def synchronize(model):
    """Synchronize target and draft devices."""
    torch.cuda.synchronize(model.target_device)
    torch.cuda.synchronize(model.draft_device)

def get_cache(model, required_capacity):
    """
    Return KV cache and set CUDA graph states.
    CUDA graph relies on fixed size tensors, so we have graphs corresponding to each allocated KV cache capacity.
    """

    # round capacity up to nearest multiple of 512, with minimum of 1024 (so prompts of similar lengths can reuse the same cache)
    capacity = max(1024, math.ceil(required_capacity / 512) * 512)
    synchronize(model)

    # maintain a dictionary that maps previously used cache capacities to dictionaries of KV cache and CUDA graph states
    if not hasattr(model, "_capacity_states"):
        model._capacity_states = {} # initialize on first request

    # if the current kv cache is already of required capacity, reset its state and reuse it
    if model.target_cache is not None and model.target_cache_capacity == capacity:
        model.target_cache.reset() # clear out the kv cache values
        return model.target_cache
    
    # else, save the current KV cache and CUDA graph states before switching
    if model.target_cache is not None:
        # for the current cache capacity as key, store the states as a dictionary
        model._capacity_states[model.target_cache_capacity] = {
            # for each attribute of model, include static tensors and graph/cache states
            k: v for k, v in vars(model).items() if k.startswith("static_") or k in (
                "target_cache", "target_cache_capacity", "target_graph", "draft_graph", "speculator_graph", "fallback_graph", "cached_context_len", "h_target_live_src",
            )
        }

    # pluck out the saved state for this required capacity, removing it from the dictionary
    state = model._capacity_states.pop(capacity, None) # if it doesn't exist, return None
    if state is not None:
        for k, v in state.items():
            setattr(model, k, v) # set model's attribute k to value v
        model.target_cache.reset() # clear out kv cache values
    else:
        # else, allocate a new KV cache
        model.target_cache_capacity = capacity
        model.target_cache = StaticCache(config=model.target_model.config, max_cache_len=capacity,)

        # reset CUDA graphs to be captured for this new cache capacity
        model.target_graph = None
        model.draft_graph = None
        model.static_context_kv = None
        model.fallback_graph = None # critical path refinement
        if hasattr(model, "speculator_graph"):
            model.speculator_graph = None

    return model.target_cache

@torch.inference_mode()
def generate(model, prompt, max_new_tokens, stats=None):
    """Generate response."""

    # -----------------------------------------------------------------------------
    # setup
    prompt = prompt.to(model.target_device)
    promptlen = prompt.shape[1]
    required_capacity = promptlen + max_new_tokens + BLOCK + 1 # prompt length + max generation length + verification block length
    cache = get_cache(model, required_capacity) # get kv cache
    end_of_prompt_idx = promptlen - 1
    verification_idx = end_of_prompt_idx # start index of first verification block
    num_rounds = 0 # number of SD rounds
    num_skipped = 0 # number of rounds that skipped critical path refinement
    num_accepted = 0 # number of accepted draft tokens
    response_len = 0 # number of generated tokens
    output = prompt.to(model.draft_device)
    eos_token_ids = torch.as_tensor(model.target_model.generation_config.eos_token_id, device=model.draft_device) # end of sequence token ID
    eos = False # was an end of sequence token generated?

    # -----------------------------------------------------------------------------
    # prefill
    with record_function("prefill_prompt"):
        # exclude final token in prompt, which produces logits for verifying the first draft token
        h_target = model.prefill(model.target_model, prompt[:, :-1], cache).to(model.draft_device)

    # -----------------------------------------------------------------------------
    # generate first draft
    with record_function("first_draft"):
        cond_token = prompt[:, -1:].to(model.draft_device)
        draft_tokens, draft_probs = model.first_draft(h_target, cond_token, end_of_prompt_idx)
        # first verification block, beginning with the final token in prompt
        verification_block = torch.cat([cond_token, draft_tokens], dim=1)

    # -----------------------------------------------------------------------------
    # stats
    if stats is not None:
        stats["acceptance_lengths"] = [] # list of acceptance lengths (including bonus or replacement)
        stats["proposal_lengths"] = [] # list of draft block lengths
        stats["accepted_draft_lengths"] = [] # list of acceptance lengths (excluding bonus or replacement)
        synchronize(model)
        t_decode = time.perf_counter() # to measure decoding time excluding prefill and first draft

    # -----------------------------------------------------------------------------
    # decoding loop
    while response_len < max_new_tokens and not eos:
        # store reference to current verification block
        current_block = verification_block

        # run one round of parallel speculative decoding (with verification-backbone overlap)
        with record_function("psd_round"):
            verification_block, draft_probs, h_target, accept_count, skipped = model.forward(
                cache, verification_idx, verification_block, draft_probs, h_target
            )

        # tokens to append
        append_tokens = torch.cat([
            current_block[:, 1:accept_count + 1], # accepted draft tokens
            verification_block[:, :1] # bonus/replacement token
        ], dim=1)

        # update stats
        num_rounds += 1
        num_accepted += accept_count
        num_skipped += int(skipped) # did we skip critical path refinement?
        verification_idx += accept_count + 1 # start of next verification block

        # adjust number of tokens to append to output sequence based on remaining generation capacity
        can_append = max_new_tokens - response_len
        append_tokens = append_tokens[:, :can_append]

        # check whether end of sequence token was generated
        eos_indices = torch.isin(append_tokens[0], eos_token_ids).nonzero()
        if eos_indices.numel() > 0:
            eos = True # end of sequence reached
            append_tokens = append_tokens[:, :eos_indices[0].item() + 1] # adjust append length

        if stats is not None:
            # populate stats dictionary with per round stats
            accepted_draft_length = accept_count
            proposal_length = BLOCK
            acceptance_length = accept_count + 1
            if append_tokens.shape[1] <= accept_count:
                # adjust per round stats if append length is limited by generation capacity or end of sequence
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
        stats["decoding_time"] = time.perf_counter() - t_decode # decoding time for this response

    return output, num_rounds, num_skipped, num_accepted

# for standalone inference
def main():
    # setup
    args = parse_args()
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
    target_model = Qwen3ForCausalLM.from_pretrained(TARGET_ID, dtype=dtype, attn_implementation="sdpa").eval().requires_grad_(False)
    draft_model = Qwen3DSparkModel.from_pretrained(DRAFT_PATH, dtype=dtype, attn_implementation="sdpa").eval().requires_grad_(False)
    if args.accelerated:
        speculator_model = Speculator.from_pretrained(SPECULATOR_PATH).eval().requires_grad_(False)
        model = AcceleratedPSD(target_model, draft_model, speculator_model).eval()
    else:
        model = PSD(target_model, draft_model).eval()

    # encode prompt
    prompt = encode(tokenizer, args.prompt)
    promptlen = prompt.shape[1]

    # one warmup generation
    generate(model, prompt, max_new_tokens)
    synchronize(model)

    # generate
    t0 = time.perf_counter()
    output, num_rounds, num_skipped, num_accepted = generate(model, prompt, max_new_tokens)
    synchronize(model)
    dt = time.perf_counter() - t0

    # decode response
    response = output[0, promptlen:].cpu()
    text = tokenizer.decode(response, skip_special_tokens=True)
    print(text)

    # print stats
    print(f"\nGenerated tokens: {response.numel()}, generation time: {dt:.3f}s, throughput: {response.numel() / dt:.2f} tokens/s")
    print(f"Number of SD rounds: {num_rounds}, skipped critical paths: {num_skipped}, accepted draft tokens (excluding bonus/replacement): {num_accepted}")

if __name__ == "__main__":
    main()
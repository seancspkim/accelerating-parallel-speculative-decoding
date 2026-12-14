"""
Profile accelerated parallel speculative decoding.
"""

import argparse
import time
import torch
from pathlib import Path
from torch.profiler import profile, ProfilerActivity
from transformers import AutoTokenizer
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
from modeling_qwen3 import Qwen3ForCausalLM
from model import AcceleratedPSD, Speculator
from engine import encode, generate, synchronize
from engine import dtype, TARGET_ID, DRAFT_ID, SPECULATOR_PATH, maxlen

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--outdir", default="profiles")
    return p.parse_args()

def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
    prompt = encode(tokenizer, args.prompt)
    promptlen = prompt.shape[1]

    target_model = Qwen3ForCausalLM.from_pretrained(TARGET_ID, dtype=dtype, attn_implementation="sdpa").eval().requires_grad_(False)
    draft_model = Qwen3DSparkModel.from_pretrained(DRAFT_ID, dtype=dtype, attn_implementation="flex_attention").eval().requires_grad_(False)
    speculator_model = Speculator.from_pretrained(SPECULATOR_PATH).eval().requires_grad_(False)
    model = AcceleratedPSD(target_model, draft_model, speculator_model).eval()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    synchronize(model)

    # warmup
    for _ in range(args.warmup):
        generate(model, prompt, maxlen)
        synchronize(model)
    torch.manual_seed(args.seed)

    # measure generation performance without profiling overhead
    synchronize(model)
    t0 = time.perf_counter()
    stats = {}
    output, num_rounds, num_skipped, num_accepted = generate(model, prompt, maxlen, stats=stats)
    synchronize(model)
    dt_generation = time.perf_counter() - t0

    # generation stats
    response = output[0, promptlen:].cpu()
    avg_accept_len = (num_accepted + num_rounds) / num_rounds
    print(tokenizer.decode(response, skip_special_tokens=True))
    print(f"\nGenerated tokens: {response.numel()}, generation time: {dt_generation:.3f}s, throughput: {response.numel() / dt_generation:.2f} tokens/s")
    print(f"Number of SD rounds: {num_rounds}, accepted draft tokens (excluding bonus/replacement): {num_accepted}, skipped critical paths: {num_skipped}")
    print(f"Mean acceptance length (including bonus/replacement): {avg_accept_len:.3f}, critical path skip rate: {num_skipped / num_rounds:.2%}, mean end-to-end time per round: {dt_generation / num_rounds * 1000:.3f}ms")
    print(f"Decoding throughput: {response.numel() / stats['decoding_time']:.2f} tokens/s, mean decoding time per round: {stats['decoding_time'] / num_rounds * 1000:.3f}ms")

    # profile generation
    synchronize(model)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, profile_memory=True, with_stack=False) as prof:
        generate(model, prompt, maxlen)
        synchronize(model)

    # export execution trace
    prof.export_chrome_trace(str(outdir / "trace.json"))

    # operation stats
    cuda_stats = prof.key_averages().table(sort_by="cuda_time_total", row_limit=50)
    cpu_stats = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=50)
    print(cuda_stats)
    print(cpu_stats)

    # save stats
    (outdir / "cuda_stats.txt").write_text(cuda_stats)
    (outdir / "cpu_stats.txt").write_text(cpu_stats)
    print(f"\nProfile saved to {outdir}")

if __name__ == "__main__":
    main()
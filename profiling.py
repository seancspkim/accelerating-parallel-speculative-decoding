"""
Profile parallel speculative decoding.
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
from psd import PSD
from engine import encode, generate, synchronize
from engine import dtype, TARGET_ID, DRAFT_ID, SPECULATOR_PATH, maxlen

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--outdir", default="profiles")
    p.add_argument("--baseline", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
    prompt = encode(tokenizer, args.prompt)
    promptlen = prompt.shape[1]

    target_model = Qwen3ForCausalLM.from_pretrained(TARGET_ID, dtype=dtype, attn_implementation="sdpa").eval().requires_grad_(False)
    draft_model = Qwen3DSparkModel.from_pretrained(DRAFT_ID, dtype=dtype, attn_implementation="flex_attention").eval().requires_grad_(False)
    if args.baseline:
        model = PSD(target_model, draft_model).eval()
    else:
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


def benchmark_profile():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--outdir", default="profiles/benchmark")
    benchmark_args = parser.parse_args()

    import csv
    import time
    import random
    import torch
    from pathlib import Path
    from statistics import mean
    from transformers import AutoTokenizer
    from deepspec.eval.base_evaluator import load_and_process_dataset
    from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
    from deepspec.utils import seed_all
    from modeling_qwen3 import Qwen3ForCausalLM
    from model import AcceleratedPSD, Speculator, BLOCK
    from engine import encode, generate, synchronize
    from eval import TASKS

    SEED = 980406
    MAXLEN = 512

    target_id = "Qwen/Qwen3-8B"
    draft_id = DRAFT_ID
    speculator_path = SPECULATOR_PATH

    target = Qwen3ForCausalLM.from_pretrained(target_id, dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False)
    draft = Qwen3DSparkModel.from_pretrained(draft_id, dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False)
    speculator = Speculator.from_pretrained(speculator_path).eval().requires_grad_(False)
    model = AcceleratedPSD(target, draft, speculator).eval()
    tokenizer = AutoTokenizer.from_pretrained(target_id)

    def event(stream, external=False):
        e = torch.cuda.Event(enable_timing=True, external=external)
        e.record(stream)
        return e

    def calibrate():
        a = event(model.target_stream)
        model.draft_stream.wait_event(a)
        b = event(model.draft_stream)
        model.target_stream.wait_event(b)
        c = event(model.target_stream)
        c.synchronize()
        return a, b, c

    phase_start = torch.cuda.Event(enable_timing=True, external=True)
    phase_mid = torch.cuda.Event(enable_timing=True, external=True)
    phase_end = torch.cuda.Event(enable_timing=True, external=True)

    inside = False
    active = False
    current = None
    sample_rows = []

    original_speculative = model.speculative_refine
    original_refinement = model.refinement
    original_forward = model.forward

    def speculative(*args, **kwargs):
        nonlocal inside
        inside = True
        phase_start.record(model.speculator_stream)
        try:
            result = original_speculative(*args, **kwargs)
            phase_end.record(model.speculator_stream)
            return result
        finally:
            inside = False

    def refinement(*args, **kwargs):
        if inside:
            phase_mid.record(model.speculator_stream)
        return original_refinement(*args, **kwargs)

    model.speculative_refine = speculative
    model.refinement = refinement

    def instrument(method, name, stream, device):
        original = getattr(model, method)

        def wrapped(*args, **kwargs):
            if not active:
                return original(*args, **kwargs)

            start = event(stream)
            result = original(*args, **kwargs)
            end = event(stream)

            current["events"][name] = (start, end, device)
            return result

        setattr(model, method, wrapped)

    instrument("replay_target_graph", "target", model.target_stream, 0)
    instrument("replay_draft_graph", "draft", model.draft_stream, 1)
    instrument("replay_speculator_graph", "speculative", model.speculator_stream, 1)
    instrument("verification", "verification", model.verification_stream, 1)
    instrument("verify_speculation", "finalization", model.speculator_stream, 1)
    instrument("replay_fallback_graph", "fallback", model.speculator_stream, 1)

    def finish_round(row):
        row["end"] = event(torch.cuda.current_stream(model.draft_device))
        phase_end.synchronize()
        anchor = row["events"]["speculative"][0]
        row["prediction_start"] = anchor.elapsed_time(phase_start)
        row["prediction_end"] = anchor.elapsed_time(phase_mid)
        row["refinement_end"] = anchor.elapsed_time(phase_end)

    def forward(*args, **kwargs):
        nonlocal current

        if not active:
            return original_forward(*args, **kwargs)

        if current is not None:
            finish_round(current)

        current = {
            "start": event(torch.cuda.current_stream(model.draft_device)),
            "position": int(args[1]),
            "events": {},
            "cold": any(getattr(model, g) is None for g in ("target_graph", "draft_graph", "speculator_graph", "fallback_graph")),
        }

        result = original_forward(*args, **kwargs)
        current["accepted"] = int(result[-2])
        current["skipped"] = int(result[-1])
        assert ("fallback" in current["events"]) == (not current["skipped"])
        sample_rows.append(current)
        return result

    model.forward = forward

    datasets = {}
    for task, limit in TASKS:
        data = load_and_process_dataset(task)
        if len(data) > limit:
            random.Random(SEED).shuffle(data)
            data = data[:limit]
        indices = list(range(len(data)))
        random.Random(SEED).shuffle(indices)
        datasets[task] = [(i, data[i]["turns"][0]) for i in indices]

    rows = []
    warm_capacities = set()
    calibration_errors = []

    for j in range(max(len(d) for d in datasets.values())):
        for task, data in datasets.items():
            if j >= len(data):
                continue

            index, text = data[j]
            prompt = encode(tokenizer, text)
            required = prompt.shape[1] + MAXLEN + BLOCK + 1
            capacity = max(1024, ((required + 511) // 512) * 512)

            active = False
            if capacity not in warm_capacities:
                for attempt in range(3):
                    seed_all(SEED + 10000 + attempt)
                    generate(model, prompt, MAXLEN)
                    synchronize(model)
                    if model.fallback_graph is not None:
                        break
                warm_capacities.add(capacity)

            seed_all(SEED + index)
            synchronize(model)
            ref0, ref1, bracket0 = calibrate()

            current = None
            sample_rows = []
            active = True

            generate(model, prompt, MAXLEN)
            synchronize(model)
            finish_round(current)
            synchronize(model)

            active = False

            end0, end1, bracket1 = calibrate()
            offset = ref0.elapsed_time(bracket0) / 2
            final_offset = (ref0.elapsed_time(end0) + ref0.elapsed_time(bracket1)) / 2
            scale = (final_offset - offset) / ref1.elapsed_time(end1)
            calibration_errors.append(max(offset, end0.elapsed_time(bracket1) / 2))

            def timestamp(e, device):
                if device == 0:
                    return ref0.elapsed_time(e)
                return offset + scale * ref1.elapsed_time(e)

            for r in sample_rows[:-1]:
                if r["cold"]:
                    continue

                origin = timestamp(r["events"]["target"][0], 0)
                row = {
                    "dataset": task,
                    "sample": index,
                    "position": r["position"],
                    "accepted": r["accepted"],
                    "skipped": r["skipped"],
                    "round_ms": r["start"].elapsed_time(r["end"]),
                }

                for name in ("target", "draft", "speculative", "verification", "finalization", "fallback"):
                    values = r["events"].get(name)
                    if values is None:
                        row[name + "_start"] = ""
                        row[name + "_end"] = ""
                        row[name + "_ms"] = 0.0
                        continue

                    a, b, device = values
                    start = timestamp(a, device) - origin
                    end = timestamp(b, device) - origin
                    row[name + "_start"] = start
                    row[name + "_end"] = end
                    row[name + "_ms"] = end - start

                anchor = row["speculative_start"]
                row["prediction_start"] = anchor + scale * r["prediction_start"]
                row["prediction_end"] = anchor + scale * r["prediction_end"]
                row["prediction_ms"] = row["prediction_end"] - row["prediction_start"]
                row["refinement_start"] = row["prediction_end"]
                row["refinement_end"] = anchor + scale * r["refinement_end"]
                row["refinement_ms"] = row["refinement_end"] - row["refinement_start"]
                row["total_end"] = timestamp(r["end"], 1) - origin
                row["overhead_start"] = row["target_end"]
                row["overhead_end"] = row["total_end"] if row["skipped"] else row["fallback_start"]
                row["overhead_ms"] = row["overhead_end"] - row["overhead_start"]
                rows.append(row)

            print(f"{task}: {len(rows)} valid rounds collected", flush=True)

        if j >= 2 and len(rows) >= 2000:
            break

    out = Path(benchmark_args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "rounds.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nMaximum calibration uncertainty estimate: {max(calibration_errors):.4f} ms")

    for skipped in (1, 0):
        group = [r for r in rows if r["skipped"] == skipped]

        print(f"\n===== {'SKIPPED' if skipped else 'FALLBACK'} AVERAGE ({len(group)} rounds) =====")
        print(f"{'Component':25s} {'Start':>10s} {'End':>10s} {'Latency':>10s}")

        for name in ("target", "draft", "prediction", "refinement", "overhead", "fallback"):
            if name == "fallback" and skipped:
                continue
            a = mean(r[name + "_start"] for r in group)
            b = mean(r[name + "_end"] for r in group)
            d = mean(r[name + "_ms"] for r in group)
            print(f"{name:25s} {a:10.3f} {b:10.3f} {d:10.3f}")

        print(f"Mean end-to-end round: {mean(r['round_ms'] for r in group):.4f} ms")

    s = mean(r["round_ms"] for r in rows if r["skipped"])
    f = mean(r["round_ms"] for r in rows if not r["skipped"])

    print(f"\nLatency saved: {f-s:.4f} ms")
    print(f"Latency reduction: {(f-s)/f:.2%}")


if __name__ == "__main__":
    import sys
    if "--benchmark" in sys.argv:
        benchmark_profile()
    else:
        main()

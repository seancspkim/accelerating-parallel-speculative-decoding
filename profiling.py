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
    import csv
    import sys
    import time
    import random
    import torch
    from pathlib import Path
    from collections import defaultdict
    from statistics import mean
    from transformers import AutoTokenizer
    from huggingface_hub import hf_hub_download
    from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
    from deepspec.eval.base_evaluator import load_and_process_dataset
    from deepspec.utils import seed_all
    from modeling_qwen3 import Qwen3ForCausalLM
    from model import AcceleratedPSD, Speculator, BLOCK
    from engine import encode, generate, synchronize
    from eval import TASKS

    SEED = 980406
    MAXLEN = 512
    MIN_ROUNDS = 2000

    outdir = Path(sys.argv[sys.argv.index('--outdir') + 1])
    outdir.mkdir(parents=True, exist_ok=True)

    target_id = "Qwen/Qwen3-8B"
    draft_id = "seankim42/Qwen3-8B-MDFlash"
    speculator_path = hf_hub_download(repo_id="seankim42/Qwen3-8B-Speculative-Refinement", filename="checkpoints/step_200000/speculator.pt", local_files_only=True)

    seed_all(SEED)

    target = Qwen3ForCausalLM.from_pretrained(target_id, dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False)
    draft = Qwen3DSparkModel.from_pretrained(draft_id, dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False)
    speculator = Speculator.from_pretrained(speculator_path).eval().requires_grad_(False)
    model = AcceleratedPSD(target, draft, speculator).eval()
    tokenizer = AutoTokenizer.from_pretrained(target_id)

    datasets = {}

    for task, limit in TASKS:
        dataset = load_and_process_dataset(task)
        if len(dataset) > limit:
            random.Random(SEED).shuffle(dataset)
            dataset = dataset[:limit]
        indices = list(range(len(dataset)))
        random.Random(SEED).shuffle(indices)
        datasets[task] = [(task, i, dataset[i]["turns"][0]) for i in indices]

    active = False
    components = False
    current = None
    sample_rows = []
    original_forward = model.forward

    def timed_forward(*args, **kwargs):
        nonlocal current

        now = time.perf_counter()

        if not active:
            return original_forward(*args, **kwargs)

        if current is not None:
            current["round_ms"] = (now - current["start"]) * 1000

        current = {
            "start": now,
            "position": int(args[1]),
            "fallback_calls": 0,
            "cold": int(any(getattr(model, g) is None for g in ("target_graph", "draft_graph", "speculator_graph", "fallback_graph"))),
            "last": 0,
            "events": {},
        }

        result = original_forward(*args, **kwargs)

        current["accepted"] = int(result[-2])
        current["skipped"] = int(result[-1])

        assert current["fallback_calls"] == 1 - current["skipped"]

        sample_rows.append(current)
        return result

    model.forward = timed_forward

    def instrument(method, label, stream):
        original = getattr(model, method)

        def wrapped(*args, **kwargs):
            if not active:
                return original(*args, **kwargs)

            if label == "fallback":
                current["fallback_calls"] += 1

            if not components:
                return original(*args, **kwargs)

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record(stream)
            result = original(*args, **kwargs)
            end.record(stream)

            current["events"][label] = (start, end)
            return result

        setattr(model, method, wrapped)

    instrument("replay_target_graph", "target", model.target_stream)
    instrument("replay_draft_graph", "draft", model.draft_stream)
    instrument("replay_speculator_graph", "speculative", model.speculator_stream)
    instrument("verification", "verification", model.verification_stream)
    instrument("verify_speculation", "finalization", model.speculator_stream)
    instrument("replay_fallback_graph", "fallback", model.speculator_stream)

    warm_capacities = set()

    def run_sample(item, instrumented):
        nonlocal active, components, current, sample_rows

        task, index, text = item
        prompt = encode(tokenizer, text)
        promptlen = prompt.shape[1]
        required = promptlen + MAXLEN + BLOCK + 1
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

        current = None
        sample_rows = []
        components = instrumented
        active = True

        stats = {}
        output, rounds, skipped, accepted = generate(model, prompt, MAXLEN, stats=stats)
        synchronize(model)

        end = time.perf_counter()
        active = False

        if current is not None:
            current["round_ms"] = (end - current["start"]) * 1000
            current["last"] = 1

        assert len(sample_rows) == rounds
        assert sum(r["skipped"] for r in sample_rows) == skipped

        for r in sample_rows:
            r["dataset"] = task
            r["sample"] = index
            r["prompt_tokens"] = promptlen
            r["context_bucket"] = (r["position"] - promptlen + 1) // 128

            for component in ("target", "draft", "speculative", "verification", "finalization", "fallback"):
                events = r["events"].get(component)
                r[component + "_ms"] = events[0].elapsed_time(events[1]) if events else 0.0

            del r["events"]
            del r["start"]

        print(f"{task:16s} sample={index:4d} rounds={rounds:4d} skipped={skipped:4d} instrumented={instrumented}", flush=True)

        return sample_rows

    def valid(rows):
        return [r for r in rows if not r["cold"] and not r["last"]]

    def matched_groups(rows):
        groups = defaultdict(lambda: {0: [], 1: []})

        for r in rows:
            key = (r["dataset"], r["sample"], r["accepted"], r["context_bucket"])
            groups[key][r["skipped"]].append(r)

        return [(g[0], g[1], min(len(g[0]), len(g[1]))) for g in groups.values() if g[0] and g[1]]

    def summarize(rows, instrumented):
        rows = valid(rows)

        fallback = [r for r in rows if not r["skipped"]]
        success = [r for r in rows if r["skipped"]]

        print("\n===== Overall averages =====")
        print(f"Valid rounds: {len(rows)}")
        print(f"Successful refinement: {len(success)}")
        print(f"Fallback: {len(fallback)}")
        print(f"Success rate: {len(success) / len(rows):.2%}")

        fields = ["round_ms"]

        if instrumented:
            fields += ["target_ms", "draft_ms", "speculative_ms", "verification_ms", "finalization_ms", "fallback_ms"]

        print(f"{'Component':20s} {'Success':>12s} {'Fallback':>12s} {'Difference':>12s}")

        for field in fields:
            s = mean(r[field] for r in success)
            f = mean(r[field] for r in fallback)
            print(f"{field:20s} {s:12.4f} {f:12.4f} {f-s:12.4f}")

        s = mean(r["round_ms"] for r in success)
        f = mean(r["round_ms"] for r in fallback)

        print(f"Raw latency reduction: {(f-s)/f:.2%}")

        groups = matched_groups(rows)
        weight = sum(w for _, _, w in groups)

        assert weight > 0

        print("\n===== Matched averages =====")
        print(f"Matched strata: {len(groups)}")
        print(f"Effective matched rounds per path: {weight}")

        values = {}

        for field in fields:
            f = sum(w * mean(r[field] for r in a) for a, b, w in groups) / weight
            s = sum(w * mean(r[field] for r in b) for a, b, w in groups) / weight
            values[field] = (s, f)
            print(f"{field:20s} {s:12.4f} {f:12.4f} {f-s:12.4f}")

        s, f = values["round_ms"]

        print(f"Matched full fallback penalty: {f-s:.4f} ms")
        print(f"Matched latency reduction: {(f-s)/f:.2%}")

        if instrumented:
            s, f = values["finalization_ms"]
            penalty = f - s
            replay = values["fallback_ms"][1]

            print(f"Incremental finalization cost: {penalty:.4f} ms")
            print(f"Fallback replay cost: {replay:.4f} ms")
            print(f"Additional finalization overhead estimate: {penalty-replay:.4f} ms")

    def save(rows, filename):
        with open(outdir / filename, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


    all_rows = []
    trace_rows = []
    traced = False

    for j in range(max(len(d) for d in datasets.values())):
        for task in datasets:
            if j >= len(datasets[task]):
                continue

            item = datasets[task][j]

            if task == "math500" and not traced:
                prompt = encode(tokenizer, item[2])
                required = prompt.shape[1] + MAXLEN + BLOCK + 1
                capacity = max(1024, ((required + 511) // 512) * 512)

                if capacity not in warm_capacities:
                    for attempt in range(3):
                        seed_all(SEED + 10000 + attempt)
                        generate(model, prompt, MAXLEN)
                        synchronize(model)
                        if model.fallback_graph is not None:
                            break
                    warm_capacities.add(capacity)

                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False, profile_memory=False) as prof:
                    trace_rows = run_sample(item, True)

                prof.export_chrome_trace(str(outdir / "trace.json"))
                save(trace_rows, "trace_rounds.csv")
                traced = True

            else:
                all_rows.extend(run_sample(item, True))

        if j >= 4 and len(valid(all_rows)) >= MIN_ROUNDS:
            break

    save(all_rows, "rounds.csv")
    summarize(all_rows, True)

    import json

    with open(outdir / "trace.json") as f:
        events = json.load(f)["traceEvents"]

    gpu = sorted([e for e in events if e.get("cat") == "gpu_user_annotation" and e.get("ph") == "X"], key=lambda e: e["ts"])
    targets = [e for e in gpu if e["name"] == "target_forward"]

    assert len(targets) == len(trace_rows), (len(targets), len(trace_rows))

    with open(outdir / "timeline.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "skipped", "component", "start_ms", "end_ms", "latency_ms"])

        for i in range(1, len(targets)-1):
            start = targets[i]["ts"]
            end = targets[i+1]["ts"]
            for e in gpu:
                if start <= e["ts"] < end:
                    a = (e["ts"] - start) / 1000
                    b = a + e["dur"] / 1000
                    writer.writerow([i, trace_rows[i]["skipped"], e["name"], a, b, b-a])

    print("\\nSaved round measurements, trace, and timeline to", outdir)


if __name__ == "__main__":
    import sys
    if "--benchmark" in sys.argv:
        benchmark_profile()
    else:
        main()

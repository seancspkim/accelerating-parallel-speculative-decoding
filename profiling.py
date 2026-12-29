"""
Profiler for accelerated parallel speculative decoding.

Notes:
- Run with --prompt to profile a single prompt using PyTorch Profiler.
- Run with --bench to measure component-level latency on benchmark samples.
"""

import os
import argparse
import csv
import time
import math
import torch
from pathlib import Path
from statistics import mean
from torch.profiler import profile, ProfilerActivity
from transformers import AutoTokenizer
from deepspec.eval.base_evaluator import load_and_process_dataset
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
from deepspec.utils import seed_all
from modeling_qwen3 import Qwen3ForCausalLM
from model import AcceleratedPSD, Speculator, BLOCK
from psd import PSD
from engine import encode, generate, synchronize
from engine import dtype, TARGET_ID, DRAFT_PATH, SPECULATOR_PATH, max_new_tokens
from eval import TASKS

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", action="store_true") # profile on benchmark samples using CUDA events
    p.add_argument("--prompt", type=str, default=None) # profile on provided prompt using PyTorch Profiler
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--outdir", default="profiles")
    p.add_argument("--baseline", action="store_true") # use baseline parallel speculative decoding without speculative refinement acceleration (for single prompt case)
    args = p.parse_args()
    return args

def profile_prompt(args):
    """
    Profile generation for a single provided prompt using PyTorch Profiler.
    Saves trace.json, cuda_stats.txt, and cpu_stats.txt to output directory.
    """
    # setup
    torch.manual_seed(args.seed)
    target_model = Qwen3ForCausalLM.from_pretrained(TARGET_ID, dtype=dtype, attn_implementation="sdpa").eval().requires_grad_(False)
    draft_model = Qwen3DSparkModel.from_pretrained(DRAFT_PATH, dtype=dtype, attn_implementation="sdpa").eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
    prompt = encode(tokenizer, args.prompt)
    promptlen = prompt.shape[1]
    if args.baseline:
        # vanilla
        model = PSD(target_model, draft_model).eval()
    else:
        # accelerated
        speculator_model = Speculator.from_pretrained(SPECULATOR_PATH).eval().requires_grad_(False)
        model = AcceleratedPSD(target_model, draft_model, speculator_model).eval()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    synchronize(model)

    # warmup
    for _ in range(args.warmup):
        generate(model, prompt, max_new_tokens)
        synchronize(model)
    torch.manual_seed(args.seed)

    # measure generation performance without profiling overhead
    synchronize(model)
    t0 = time.perf_counter()
    stats = {}
    output, num_rounds, num_skipped, num_accepted = generate(model, prompt, max_new_tokens, stats=stats)
    synchronize(model)
    dt = time.perf_counter() - t0

    # generation stats
    response = output[0, promptlen:].cpu()
    avg_accept_len = (num_accepted + num_rounds) / num_rounds
    print(tokenizer.decode(response, skip_special_tokens=True))
    print(f"\nGenerated tokens: {response.numel()}, generation time: {dt:.3f}s, throughput: {response.numel() / dt:.2f} tokens/s")
    print(f"Number of SD rounds: {num_rounds}, accepted draft tokens (excluding bonus/replacement): {num_accepted}, skipped critical paths: {num_skipped}")
    print(f"Mean acceptance length (including bonus/replacement): {avg_accept_len:.3f}, critical path skip rate: {num_skipped / num_rounds:.2%}, mean end-to-end time per round: {dt / num_rounds * 1000:.3f}ms")
    print(f"Decoding throughput: {response.numel() / stats['decoding_time']:.2f} tokens/s, mean decoding time per round: {stats['decoding_time'] / num_rounds * 1000:.3f}ms")

    # profile generation
    synchronize(model)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, profile_memory=True, with_stack=False) as prof:
        generate(model, prompt, max_new_tokens)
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

def profile_bench(args):
    """
    Measure component-level latency of accelerated parallel framework using prompts sampled from eval datasets.

    Key features:
    - Collects at least 2000 parallel speculative decoding rounds.
    - Outputs stats for skipped vs non-skipped rounds.
    - Measures component-level latency with CUDA events for target verification, draft backbone, speculator prediction, speculative refinement, and remaining critical path.
    - Saves results to profile_bench.csv in output directory.
    """

    # -----------------------------------------------------------------------------
    # setup

    # models
    target = Qwen3ForCausalLM.from_pretrained(TARGET_ID, dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False)
    draft = Qwen3DSparkModel.from_pretrained(DRAFT_PATH, dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False)
    speculator = Speculator.from_pretrained(SPECULATOR_PATH).eval().requires_grad_(False)
    model = AcceleratedPSD(target, draft, speculator).eval()
    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)
    speculative_refine_original = model.speculative_refine
    refinement_original = model.refinement
    forward_original = model.forward

    # speculative refinement stage events
    sr_start_event = torch.cuda.Event(enable_timing=True, external=True) 
    sr_refinement_event = torch.cuda.Event(enable_timing=True, external=True) # from sr_start_event to sr_refinement_event event is when speculator prediction occurs
    sr_end_event = torch.cuda.Event(enable_timing=True, external=True)
    in_sr = False # are we in speculative_refine()?
    
    # containers
    results = []
    result_sample = [] # per sample
    result_round = None # per round
    in_warmup = True # not profiling
    capacities_warmed = set() # KV cache capacities that have warmed up
    calibration_uncertainties = []
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # dataset
    dataset = {}
    for task, count in TASKS:
        data = load_and_process_dataset(task) # list of samples for this task
        data = data[:count]
        dataset[task] = [(i, data[i]["turns"][0]) for i in range(len(data))] # list of indices and prompts (first prompt for multiturn)

    # -----------------------------------------------------------------------------
    # helpers

    def event(stream):
        """Record timestamp via CUDA event."""
        e = torch.cuda.Event(enable_timing=True)
        e.record(stream) # enqueues CUDA event to stream, and once reached, records timestamp
        return e

    def calibrate():
        """
        Calibrate timestamps across 2 GPUs by recording sequentially:
        1. a on target stream
        2. b on draft stream 
        3. c on target stream
        This ensures b is recorded between a and c, and we approximately align the timings by assuming b occurs at halfway point.
        """
        a = event(model.target_stream)
        model.draft_stream.wait_event(a)
        b = event(model.draft_stream)
        model.target_stream.wait_event(b)
        c = event(model.target_stream)
        c.synchronize()
        return a, b, c
    
    def convert_time(a0, b0, c0, a1, b1, c1, e, device):
        """Convert draft device time (of event e) to target device time."""
        if device == 0:
            # target device
            return a0.elapsed_time(e)

        # from calibration
        dt_draft_calib = b0.elapsed_time(b1)
        t0_target = a0.elapsed_time(c0) / 2
        t1_target = a0.elapsed_time(a1) + (a1.elapsed_time(c1) / 2)
        dt_target_calib = t1_target - t0_target
        
        # for event
        dt_draft = b0.elapsed_time(e)
        dt_target = dt_draft * (dt_target_calib / dt_draft_calib)
        return dt_target + t0_target # ~= event time on target timeline
    
    def time_scale(a0, b0, c0, a1, b1, c1):
        """(dt_target_calib / dt_draft_calib)."""
        dt_draft_calib = b0.elapsed_time(b1)
        t0_target = a0.elapsed_time(c0) / 2
        t1_target = a0.elapsed_time(a1) + (a1.elapsed_time(c1) / 2)
        dt_target_calib = t1_target - t0_target
        return dt_target_calib / dt_draft_calib
    
    def end_of_round(result_round):
        """Mark end of round, and record speculative refinement stage timings."""
        result_round["end"] = event(torch.cuda.current_stream(model.draft_device))
        sr_end_event.synchronize()
        # measure speculative refinement stage timings relative to its start
        t0 = result_round["events"]["speculative"][0]
        result_round["prediction_start"] = t0.elapsed_time(sr_start_event)
        result_round["prediction_end"] = t0.elapsed_time(sr_refinement_event)
        result_round["refinement_end"] = t0.elapsed_time(sr_end_event)
    
    def result_to_result_csv(result):
        """Convert one round's profiling results into one row of profile_bench.csv."""
        result_csv = {
            "dataset": task_name,
            "sample": data_idx,
            "position": result["position"],
            "accepted": result["accepted"],
            "skipped": result["skipped"],
            "round_ms": result["start"].elapsed_time(result["end"]),
        }
        t0 = convert_time(a0, b0, c0, a1, b1, c1, result["events"]["target"][0], 0)
        for component in ("target", "draft", "speculative"):
            start_event, end_event, device = result["events"][component]
            t0_component = convert_time(a0, b0, c0, a1, b1, c1, start_event, device) - t0
            t1_component = convert_time(a0, b0, c0, a1, b1, c1, end_event, device) - t0
            dt_component = t1_component - t0_component
            result_csv[component + "_start"] = t0_component
            result_csv[component + "_end"] = t1_component
            result_csv[component + "_ms"] = dt_component
        t0_sr = result_csv["speculative_start"]
        result_csv["prediction_start"] = t0_sr + t_scale * result["prediction_start"]
        result_csv["prediction_end"] = t0_sr + t_scale * result["prediction_end"]
        result_csv["prediction_ms"] = result_csv["prediction_end"] - result_csv["prediction_start"]
        result_csv["refinement_start"] = result_csv["prediction_end"]
        result_csv["refinement_end"] = t0_sr + t_scale * result["refinement_end"]
        result_csv["refinement_ms"] = result_csv["refinement_end"] - result_csv["refinement_start"]
        result_csv["total_end"] = convert_time(a0, b0, c0, a1, b1, c1, result["end"], 1) - t0
        result_csv["critical_start"] = result_csv["target_end"]
        result_csv["critical_end"] = result_csv["total_end"]
        result_csv["critical_ms"] = result_csv["critical_end"] - result_csv["critical_start"]

        return result_csv


    # -----------------------------------------------------------------------------
    # method wrappers

    def speculative_refine_timing(*args, **kwargs):
        nonlocal in_sr
        in_sr = True
        sr_start_event.record(model.speculator_stream)
        out = speculative_refine_original(*args, **kwargs)
        sr_end_event.record(model.speculator_stream)
        in_sr = False
        return out
    model.speculative_refine = speculative_refine_timing
    
    def refinement_timing(*args, **kwargs):
        if in_sr:
            # refinement for speculative refinement, not on critical path
            sr_refinement_event.record(model.speculator_stream)
        return refinement_original(*args, **kwargs)
    model.refinement = refinement_timing

    def set_method_timing(method, name, stream, device):
        """Replace model's method with timing wrapper."""
        method_original = getattr(model, method)
        def method_timing(*args, **kwargs):
            if in_warmup:
                return method_original(*args, **kwargs)
            start_event = event(stream)
            out = method_original(*args, **kwargs)
            end_event = event(stream)
            result_round["events"][name] = (start_event, end_event, device)
            return out
        setattr(model, method, method_timing)
    set_method_timing("replay_target_graph", "target", model.target_stream, 0)
    set_method_timing("replay_draft_graph", "draft", model.draft_stream, 1)
    set_method_timing("replay_speculator_graph", "speculative", model.speculator_stream, 1)
    
    def forward_timing(*args, **kwargs):
        """One full round with timing."""
        nonlocal result_round
        if in_warmup:
            return forward_original(*args, **kwargs)
        if result_round is not None:
            end_of_round(result_round) # finish previous round
        # initialize new result for this round
        result_round = {
            "start": event(torch.cuda.current_stream(model.draft_device)), # start time
            "position": int(args[1]), # verification_idx (absolute start index of verification block)
            "events": {}, # component level timings
            "graph_missing": any(getattr(model, g) is None for g in (("target_graph",) if os.getenv("EAGER_DRAFT") == "1" else ("target_graph", "draft_graph", "speculator_graph", "fallback_graph"))),
        }
        verification_block, draft_probs, h_target, accept_count, skipped = forward_original(*args, **kwargs)
        result_round["accepted"] = int(accept_count)
        result_round["skipped"] = int(skipped)
        result_sample.append(result_round)
        return verification_block, draft_probs, h_target, accept_count, skipped
    model.forward = forward_timing

    # -----------------------------------------------------------------------------
    # profiling
    
    # iterating over each benchmark sample
    for data_idx in range(max(len(data) for data in dataset.values())):
        for task_name, task_data in dataset.items():
            if data_idx >= len(task_data):
                continue
            seed_all(args.seed + data_idx)
            
            # get prompt
            data_idx, prompt = task_data[data_idx]
            prompt = encode(tokenizer, prompt)

            # setup KV cache
            capacity_required = prompt.shape[1] + max_new_tokens + BLOCK + 1
            capacity_required = max(1024, math.ceil(capacity_required / 512) * 512)
            in_warmup = True
            if capacity_required not in capacities_warmed:
                while True:
                    # warmup until fallback refinement graph is captured
                    generate(model, prompt, max_new_tokens)
                    synchronize(model)
                    if os.getenv("EAGER_DRAFT") == "1" or model.fallback_graph is not None:
                        break
                capacities_warmed.add(capacity_required)
            in_warmup = False

            # reset and calibrate
            result_sample = []
            result_round = None
            synchronize(model)
            a0, b0, c0 = calibrate()

            # generate and recalibrate
            generate(model, prompt, max_new_tokens)
            synchronize(model)
            end_of_round(result_round)
            synchronize(model)
            a1, b1, c1 = calibrate()
            t_scale = time_scale(a0, b0, c0, a1, b1, c1)
            in_warmup = True

            # calibration uncertainty is the max of the two half-intervals
            dt_int1 = a0.elapsed_time(c0)
            dt_int2 = a1.elapsed_time(c1)
            calibration_uncertainties.append(max(dt_int1, dt_int2) / 2)

            for result in result_sample[:-1]:
                if result["graph_missing"]:
                    continue
                results.append(result_to_result_csv(result))

            print(f"{task_name}: {len(results)} rounds profiled", flush=True)

        # measure at least 2000 rounds
        if data_idx >= 2 and len(results) >= 2000:
            break

    # -----------------------------------------------------------------------------
    # save and print results

    with open(out_dir / "profile_bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
        
    print(f"\nmaximum calibration uncertainty estimate: {max(calibration_uncertainties):.4f} ms")

    for skipped in (1, 0):
        result_group = [result for result in results if result["skipped"] == skipped]
        print(f"\nStats for {'SKIPPED' if skipped else 'FALLBACK'} rounds")
        print(f"number of rounds: {len(result_group)}")
        for component in ("target", "draft", "prediction", "refinement", "critical"):
            t0 = mean(result[component + "_start"] for result in result_group)
            t1 = mean(result[component + "_end"] for result in result_group)
            dt = mean(result[component + "_ms"] for result in result_group)
            print(f"{component}: start={t0:.3f} ms, end={t1:.3f} ms, latency={dt:.3f} ms")
        print(f"Avg. end-to-end round latency: {mean(result['round_ms'] for result in result_group):.4f} ms")

    latency_skipped = mean(result["round_ms"] for result in results if result["skipped"])
    latency_fallback = mean(result["round_ms"] for result in results if not result["skipped"])
    print(f"\nLatency reduction: {latency_fallback - latency_skipped:.4f} ms ({(latency_fallback - latency_skipped) / latency_fallback:.2%})")

def main():
    args = parse_args()
    if args.bench:
        profile_bench(args)
    else:
        profile_prompt(args)

if __name__ == "__main__":
    main()
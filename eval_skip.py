import argparse
import csv
import random
import torch
from pathlib import Path
from transformers import AutoTokenizer
from deepspec.eval.base_evaluator import load_and_process_dataset
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
from deepspec.utils import seed_all
from modeling_qwen3 import Qwen3ForCausalLM
from model import AcceleratedPSD, Speculator, BLOCK
from engine import encode, generate, synchronize, TARGET_ID, DRAFT_ID, SPECULATOR_PATH
from eval import TASKS

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft_name_or_path", default=DRAFT_ID)
    parser.add_argument("--speculator", default=SPECULATOR_PATH)
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=980406)
    parser.add_argument("--outdir", default="profiles/skip_rate_outcome")
    args = parser.parse_args()

    target = Qwen3ForCausalLM.from_pretrained(TARGET_ID, dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False)
    draft = Qwen3DSparkModel.from_pretrained(args.draft_name_or_path, dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False)
    speculator = Speculator.from_pretrained(args.speculator).eval().requires_grad_(False)
    model = AcceleratedPSD(target, draft, speculator).eval()
    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)

    counts = [0] * (BLOCK + 1)
    skips = [0] * (BLOCK + 1)
    original = model.forward

    def forward(*args_, **kwargs):
        result = original(*args_, **kwargs)
        k = int(result[-2])
        if counts[k] < args.rounds:
            counts[k] += 1
            skips[k] += int(result[-1])
        return result

    model.forward = forward

    datasets = {}
    for task, limit in TASKS:
        data = load_and_process_dataset(task)
        if len(data) > limit:
            random.Random(args.seed).shuffle(data)
            data = data[:limit]
        indices = list(range(len(data)))
        random.Random(args.seed).shuffle(indices)
        datasets[task] = [(i, data[i]["turns"][0]) for i in indices]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for j in range(max(map(len, datasets.values()))):
        for task, data in datasets.items():
            if j >= len(data):
                continue

            index, text = data[j]
            seed_all(args.seed + index)
            generate(model, encode(tokenizer, text), 512)
            synchronize(model)

            if min(counts) >= args.rounds:
                break

        print(f"Collected: {counts}", flush=True)

        with open(outdir / "results.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["outcome", "rounds", "skipped", "skip_rate"])
            for k, (n, s) in enumerate(zip(counts, skips)):
                writer.writerow([k, n, s, s / n if n else 0])

        if min(counts) >= args.rounds:
            break

    assert min(counts) == args.rounds

    for k in range(BLOCK + 1):
        print(f"k={k}: {skips[k] / counts[k]:.2%}")

if __name__ == "__main__":
    main()

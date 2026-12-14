"""
Prepare Nemotron dataset for target-generated responses.
"""

import os
import argparse
from collections import Counter

from datasets import load_dataset
from conversation_utils import strip_assistant_turns

DATA_ID = "nvidia/Puzzle-KD-Nemotron-Post-Training-Dataset-v2"
DATA_DIR = os.path.dirname(__file__)

# CLI arguments
parser = argparse.ArgumentParser()
parser.add_argument("--num_examples", type=int, default=80000)              
parser.add_argument("--seed", type=int, default=42)                         
args = parser.parse_args()

# download the Nemotron dataset
data = load_dataset(DATA_ID, split="train")
n_data = len(data)
if not 0 < args.num_examples <= n_data:
    raise ValueError(f"num_examples must be between 1 and {n_data}")
print(f"train has {n_data} examples")

# get the number of conversations to sample in each category
cat_counts = Counter(data["category"])
for cat in sorted(cat_counts):
    print(f"{cat} category has {cat_counts[cat]} examples")
n_per_cat = {cat: (args.num_examples * count) // n_data for cat, count in cat_counts.items()}
n_left = args.num_examples - sum(n_per_cat.values())
if n_left > 0:
    sorted_cats = sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)
    for i in range(n_left):
        cat = sorted_cats[i][0]
        n_per_cat[cat] += 1

# sample examples
data = data.shuffle(seed=args.seed)
sample_counts = Counter()
sample_indices = []
for idx, ex in enumerate(data):
    cat = ex["category"]
    if sample_counts[cat] < n_per_cat[cat]:
        sample_indices.append(idx)
        sample_counts[cat] += 1
    if len(sample_indices) >= args.num_examples:
        break
data = data.select(sample_indices)

# remove responses
data = data.map(strip_assistant_turns, with_indices=True)
data = data.select_columns(["uuid", "category", "messages"])

# save dataset
output_file_path = os.path.join(DATA_DIR, "prompts.jsonl")
data.to_json(output_file_path, orient="records", lines=True, force_ascii=False)
print(f"prompts.jsonl has {len(data)} examples")
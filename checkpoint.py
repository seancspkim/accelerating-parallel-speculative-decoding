"""
Download checkpoints.
"""

import argparse
import os
import shutil
from huggingface_hub import hf_hub_download
from modelscope.hub.snapshot_download import snapshot_download

parser = argparse.ArgumentParser()
parser.add_argument("--speculator", action="store_true")
parser.add_argument("--backbone", action="store_true")
args = parser.parse_args()

# speculator for accelerated parallel speculative decoding
if args.speculator:
    path = hf_hub_download(repo_id="seankim42/Qwen3-8B-Speculative-Refinement", filename="checkpoints/step_200000/speculator.pt")
    os.makedirs("checkpoints/psd_speculator", exist_ok=True)
    shutil.copyfile(path, "checkpoints/psd_speculator/speculator.pt")

# mdflash backbone for parallel speculative decoding
if args.backbone:
    snapshot_download("fvliang/Qwen3-8B-MDFlash", local_dir="checkpoints/mdflash")
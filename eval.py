"""For evaluating the SD methods."""

from __future__ import annotations
import argparse
import json
from deepspec.utils import CustomJSONEncoder
from cuda_evaluator import GraphDSparkEvaluator, GraphEagle3Evaluator, GraphAREvaluator
from deepspec.eval.psd import PSDEvaluator

# list of benchmark datasets
TASKS = [
    # Math
    ("gsm8k", 500),
    ("math500", 500),
    ("aime25",30),

    # Code
    ("humaneval", 164),
    ("mbpp", 256),
    ("livecodebench", 500),

    # Chat
    ("mt-bench", 80),
    ("alpaca", 500),
    ("arena-hard-v2", 500),
]

def parse_args():
    # parse command line args
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["ar", "eagle3", "dflash", "dspark", "psd", "accelerated-psd"], required=True)
    parser.add_argument("--target_name_or_path", type=str, required=True)
    parser.add_argument("--draft_name_or_path", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speculator", type=str, default="checkpoints/psd_speculator/speculator.pt")
    args = parser.parse_args()

    if args.method == "ar":
        args.draft_name_or_path = "AR" # placeholder for compatibility
    args.psd = args.method == "psd"
    args.accelerated_psd = args.method == "accelerated-psd"
    args.tasks = TASKS

    # ------------------------------------
    # for DeepSpec compatibility
    args.confidence_threshold = 0.0
    args.step = None
    args.tensorboard_dir = None
    # ------------------------------------

    return args

def main(args):
    local_rank = 0
    print(json.dumps(args, indent=4, cls=CustomJSONEncoder), flush=True) # print eval config

    # load evaluator
    if args.psd or args.accelerated_psd:
        # Parallel methods
        evaluator = PSDEvaluator(local_rank, args)
    elif args.method == "ar":
        # AR baseline
        evaluator = GraphAREvaluator(local_rank, args)
    elif args.method == "eagle3":
        # Eagle
        evaluator = GraphEagle3Evaluator(local_rank, args)
    else:
        # DSpark and DFlash
        evaluator = GraphDSparkEvaluator(local_rank, args)
        evaluator.confidence_head_recorder = None
        evaluator.draft_model.confidence_head = None

    # run eval
    evaluator.evaluate() 
    evaluator.clean_up() 

if __name__ == "__main__":
    args = parse_args()
    main(args)
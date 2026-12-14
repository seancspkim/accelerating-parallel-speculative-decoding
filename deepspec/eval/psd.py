"""
PSD evaluator for DeepSpec benchmark.
"""

import torch
import torch.distributed as dist
from types import SimpleNamespace
from transformers import AutoTokenizer
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
from deepspec.eval.base_evaluator import BaseEvaluator
from modeling_qwen3 import Qwen3ForCausalLM
from psd import PSD, BLOCK
from model import AcceleratedPSD, Speculator
from engine import generate, synchronize

dtype = torch.bfloat16

class PSDEvaluator(BaseEvaluator):

    def __init__(self, local_rank, args):
        self.args = args
        self.device = torch.device("cuda:0")
        self.global_rank = 0
        self.world_size = 1
        self.tasks = args.tasks

        torch.cuda.set_device(self.device)
        dist.init_process_group(backend="nccl", init_method="tcp://127.0.0.1:29500", rank=0, world_size=1,)

        self.target_model, self.draft_model, self.tokenizer = self.build_models()
        self.metrics_rows = []

    @property
    def max_proposal_tokens(self):
        return BLOCK

    def build_models(self):
        tokenizer = AutoTokenizer.from_pretrained(self.args.target_name_or_path)
        target = Qwen3ForCausalLM.from_pretrained(self.args.target_name_or_path, dtype=dtype, attn_implementation="sdpa").eval().requires_grad_(False)
        draft = Qwen3DSparkModel.from_pretrained(self.args.draft_name_or_path, dtype=dtype, attn_implementation="sdpa").eval().requires_grad_(False)
        if self.args.accelerated_psd:
            speculator = Speculator.from_pretrained(self.args.speculator).eval().requires_grad_(False)
            self.model = AcceleratedPSD(target, draft, speculator).eval()
        else:
            self.model = PSD(target, draft).eval()
        synchronize(self.model)
        return target, draft, tokenizer

    def generate_one_sample(self, *, input_ids, stop_token_ids):
        stats = {}
        output, num_rounds, num_skipped, num_accepted = generate(self.model, input_ids, self.args.max_new_tokens, stats=stats,)
        return SimpleNamespace(
            output_ids=output,
            num_input_tokens=input_ids.shape[1],
            num_output_tokens=output.shape[1] - input_ids.shape[1],
            acceptance_lengths=stats["acceptance_lengths"],
            proposal_lengths=stats["proposal_lengths"],
            accepted_draft_lengths=stats["accepted_draft_lengths"],
            verify_count=num_rounds,
            num_skipped=num_skipped,
            decoding_time=stats["decoding_time"],
            num_decoded_tokens=output.shape[1] - input_ids.shape[1],
        )
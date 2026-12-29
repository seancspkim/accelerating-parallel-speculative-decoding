"""
Evaluator for autoregressive baseline.
"""

import argparse
import json
import time
import torch
import torch.distributed as dist
from types import SimpleNamespace
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
from deepspec.eval.base_evaluator import BaseEvaluator
from deepspec.utils import CustomJSONEncoder

DTYPE = torch.bfloat16


class AREvaluator(BaseEvaluator):

    def __init__(self, local_rank, args):
        self.args = args
        self.device = torch.device("cuda:0")
        self.global_rank = 0
        self.world_size = 1
        self.tasks = args.tasks

        torch.cuda.set_device(self.device)
        dist.init_process_group(
            backend="nccl",
            init_method="tcp://127.0.0.1:29500",
            rank=0,
            world_size=1,
        )

        self.target_model, self.draft_model, self.tokenizer = self.build_models()
        self.metrics_rows = []

    @property
    def max_proposal_tokens(self):
        return 0

    def build_models(self):
        tokenizer = AutoTokenizer.from_pretrained(
            self.args.target_name_or_path
        )
        target = AutoModelForCausalLM.from_pretrained(
            self.args.target_name_or_path,
            dtype=DTYPE,
            attn_implementation="sdpa",
        ).to(self.device).eval().requires_grad_(False)

        return target, None, tokenizer

    def sample(self, logits):
        if self.args.temperature == 0:
            return logits.argmax(dim=-1, keepdim=True)

        probs = torch.softmax(
            logits.float() / self.args.temperature, dim=-1
        )
        return torch.multinomial(probs, 1)

    @torch.inference_mode()
    def generate_one_sample(self, *, input_ids, stop_token_ids):
        prompt = input_ids.to(self.device)
        promptlen = prompt.shape[1]
        maxlen = self.args.max_new_tokens

        cache = DynamicCache()
        eos_ids = set(stop_token_ids or [])

        # prefill
        output = self.target_model(
            input_ids=prompt,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )

        token = self.sample(output.logits[:, -1, :])
        generated = [token]

        # decoding
        torch.cuda.synchronize(self.device)
        t_decode = time.perf_counter()

        for _ in range(maxlen - 1):
            if token.item() in eos_ids:
                break

            output = self.target_model(
                input_ids=token,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )

            token = self.sample(output.logits[:, -1, :])
            generated.append(token)

        torch.cuda.synchronize(self.device)
        decoding_time = time.perf_counter() - t_decode

        num_generated = len(generated)
        num_decoded = num_generated - 1
        output_ids = torch.cat([prompt] + generated, dim=1)

        return SimpleNamespace(
            output_ids=output_ids,
            num_input_tokens=promptlen,
            num_output_tokens=num_generated,
            acceptance_lengths=[1] * num_decoded,
            proposal_lengths=[0] * num_decoded,
            accepted_draft_lengths=[0] * num_decoded,
            verify_count=num_decoded,
            num_skipped=0,
            decoding_time=decoding_time,
            num_decoded_tokens=num_decoded,
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target_name_or_path", default="Qwen/Qwen3-8B"
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=980406)
    args = parser.parse_args()

    from eval import TASKS
    args.tasks = list(TASKS)
    args.draft_name_or_path = "AR"
    args.psd = False
    args.accelerated_psd = False
    args.tensorboard_dir = None
    args.step = None

    return args


def main():
    args = parse_args()
    print(json.dumps(args, indent=4, cls=CustomJSONEncoder), flush=True)

    evaluator = AREvaluator(0, args)
    evaluator.evaluate()
    evaluator.clean_up()


if __name__ == "__main__":
    main()
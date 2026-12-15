import sys
import torch
from transformers import AutoTokenizer
import eval as spec_eval
import eval_ar
from deepspec.eval import base_evaluator as base
from deepspec.eval.eagle3 import Qwen3Eagle3Evaluator
from modeling_qwen3 import Qwen3ForCausalLM
from engine_target import GraphDSparkEvaluator, CroppableStaticCache, TargetGraphState


def init_graph(evaluator):
    evaluator.states = {}
    evaluator.original_forward = evaluator.target_model.forward
    evaluator.target_model.forward = evaluator.graph_forward


def prepare_cache(evaluator, input_ids):
    required = input_ids.shape[1] + evaluator.args.max_new_tokens + evaluator.max_proposal_tokens + 1
    capacity = max(1024, ((required + 511) // 512) * 512)

    if capacity not in evaluator.states:
        cache = CroppableStaticCache(config=evaluator.target_model.config, max_cache_len=capacity)
        state = TargetGraphState(cache, capacity)
        state.all_positions = torch.arange(capacity, device=evaluator.device)[None]
        evaluator.states[capacity] = state

    evaluator.state = evaluator.states[capacity]
    evaluator.state.cache.reset()
    evaluator.state.prefill_done = False


class GraphEagle3Evaluator(Qwen3Eagle3Evaluator):
    capture = GraphDSparkEvaluator.capture
    graph_forward = GraphDSparkEvaluator.graph_forward

    def build_models(self):
        target, draft, tokenizer = GraphDSparkEvaluator.build_models(self)
        draft.target_layer_ids = [int(x) for x in draft.target_layer_ids]
        return target, draft, tokenizer

    def __init__(self, local_rank, args):
        super().__init__(local_rank, args)
        init_graph(self)

    @torch.inference_mode()
    def generate_one_sample(self, *, input_ids, stop_token_ids):
        prepare_cache(self, input_ids)

        original = base.DynamicCache
        base.DynamicCache = lambda *a, **kw: self.state.cache

        try:
            return super().generate_one_sample(input_ids=input_ids, stop_token_ids=stop_token_ids)
        finally:
            base.DynamicCache = original


class GraphAREvaluator(eval_ar.AREvaluator):
    capture = GraphDSparkEvaluator.capture

    def build_models(self):
        target = Qwen3ForCausalLM.from_pretrained(self.args.target_name_or_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(self.device).eval().requires_grad_(False)
        tokenizer = AutoTokenizer.from_pretrained(self.args.target_name_or_path)
        return target, None, tokenizer

    def __init__(self, local_rank, args):
        super().__init__(local_rank, args)
        init_graph(self)

    @torch.inference_mode()
    def generate_one_sample(self, *, input_ids, stop_token_ids):
        prepare_cache(self, input_ids)
        self.position = 0

        original = eval_ar.DynamicCache
        eval_ar.DynamicCache = lambda *a, **kw: self.state.cache

        try:
            return super().generate_one_sample(input_ids=input_ids, stop_token_ids=stop_token_ids)
        finally:
            eval_ar.DynamicCache = original

    @torch.inference_mode()
    def graph_forward(self, **kwargs):
        s = self.state

        start = self.position
        length = kwargs["input_ids"].shape[1]
        self.position += length

        kwargs["position_ids"] = s.all_positions[:, start:start + length]
        kwargs["past_key_values"] = s.cache

        if not s.prefill_done:
            s.prefill_done = True
            return self.original_forward(**kwargs)

        if s.graph is None:
            self.capture(kwargs, start)

        s.tokens.copy_(kwargs["input_ids"])
        s.positions.copy_(kwargs["position_ids"])
        s.mask.copy_(s.key_positions[None, None, None, :] <= s.positions[:, None, :, None])

        s.cache.crop(start)
        s.graph.replay()
        return s.output


mode = sys.argv.pop(1)

if mode == "ar":
    args = eval_ar.parse_args()
    evaluator = GraphAREvaluator(0, args)
elif mode == "eagle3":
    args = spec_eval.parse_args()
    evaluator = GraphEagle3Evaluator(0, args)
else:
    args = spec_eval.parse_args()
    evaluator = GraphDSparkEvaluator(0, args)
    evaluator.confidence_head_recorder = None
    evaluator.draft_model.confidence_head = None

try:
    evaluator.evaluate()
finally:
    evaluator.clean_up()
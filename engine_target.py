import torch
from transformers import AutoTokenizer, StaticCache
from modeling_qwen3 import Qwen3ForCausalLM
from deepspec.eval import base_evaluator as base
from deepspec.eval.dspark import Qwen3DSparkEvaluator


class CroppableStaticCache(StaticCache):
    def crop(self, max_length):
        for layer in self.layers:
            layer.cumulative_length.fill_(max_length)


class TargetGraphState:
    def __init__(self, cache, capacity):
        self.cache = cache
        self.capacity = capacity
        self.graph = None
        self.prefill_done = False


class GraphDSparkEvaluator(Qwen3DSparkEvaluator):

    def build_models(self):
        target = Qwen3ForCausalLM.from_pretrained(self.args.target_name_or_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(self.device).eval().requires_grad_(False)
        draft = self.draft_model_cls.from_pretrained(self.args.draft_name_or_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(self.device).eval().requires_grad_(False)
        tokenizer = AutoTokenizer.from_pretrained(self.args.target_name_or_path)
        return target, draft, tokenizer

    def __init__(self, local_rank, args):
        super().__init__(local_rank, args)
        self.confidence_head_recorder = None
        self.states = {}
        self.original_forward = self.target_model.forward
        self.target_model.forward = self.graph_forward

    @torch.inference_mode()
    def generate_one_sample(self, *, input_ids, stop_token_ids):
        required = input_ids.shape[1] + self.args.max_new_tokens + self.max_proposal_tokens + 1
        capacity = max(1024, ((required + 511) // 512) * 512)

        if capacity not in self.states:
            cache = CroppableStaticCache(config=self.target_model.config, max_cache_len=capacity)
            self.states[capacity] = TargetGraphState(cache, capacity)

        self.state = self.states[capacity]
        self.state.cache.reset()
        self.state.prefill_done = False

        original_cache_cls = base.DynamicCache
        base.DynamicCache = lambda *a, **kw: self.state.cache

        try:
            return super().generate_one_sample(input_ids=input_ids, stop_token_ids=stop_token_ids)
        finally:
            base.DynamicCache = original_cache_cls

    def capture(self, kwargs, start):
        s = self.state

        s.tokens = kwargs["input_ids"].clone()
        s.positions = kwargs["position_ids"].clone()
        s.key_positions = torch.arange(s.capacity, device=self.device)
        s.mask = s.key_positions[None, None, None, :] <= s.positions[:, None, :, None]

        graph_kwargs = dict(kwargs, input_ids=s.tokens, position_ids=s.positions, attention_mask={"full_attention": s.mask}, past_key_values=s.cache)
        s.cache.crop(start)
        reference = self.original_forward(**graph_kwargs).logits.clone()

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))

        with torch.cuda.stream(stream):
            for _ in range(3):
                s.cache.crop(start)
                self.original_forward(**graph_kwargs)
            s.cache.crop(start)

        stream.synchronize()
        s.graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(s.graph, stream=stream):
            s.output = self.original_forward(**graph_kwargs)

        torch.cuda.current_stream(self.device).wait_stream(stream)

        s.cache.crop(start)
        s.graph.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(s.output.logits, reference, atol=0.05, rtol=0.02)
        print(f"Target graph captured and validated (capacity={s.capacity})", flush=True)

    @torch.inference_mode()
    def graph_forward(self, **kwargs):
        s = self.state
        kwargs["past_key_values"] = s.cache

        if not s.prefill_done:
            s.prefill_done = True
            return self.original_forward(**kwargs)

        start = int(kwargs["position_ids"][0, 0].item())

        if kwargs["input_ids"].shape[1] != self.max_proposal_tokens + 1:
            s.cache.crop(start)
            return self.original_forward(**kwargs)

        if s.graph is None:
            self.capture(kwargs, start)

        s.tokens.copy_(kwargs["input_ids"])
        s.positions.copy_(kwargs["position_ids"])
        s.mask.copy_(s.key_positions[None, None, None, :] <= s.positions[:, None, :, None])

        s.cache.crop(start)
        s.graph.replay()

        return s.output
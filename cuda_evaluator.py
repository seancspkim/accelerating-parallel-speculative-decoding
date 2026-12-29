"""
CUDA graph based evaluator for non-parallel baselines.
"""

import math
import torch
from deepspec.eval import ar as eval_ar
from deepspec.eval.eagle3 import Qwen3Eagle3Evaluator
from transformers import AutoTokenizer, StaticCache
from modeling_qwen3 import Qwen3ForCausalLM
from deepspec.eval import base_evaluator as base
from deepspec.eval.dspark import Qwen3DSparkEvaluator

class CroppableStaticCache(StaticCache):
    """KV cache with adjustable length."""
    def crop(self, max_length):
        for layer in self.layers:
            layer.cumulative_length.fill_(max_length) # update the current in-use kv cache length

class TargetGraphState:
    """Class for storing KV cache and CUDA graph states."""
    def __init__(self, cache, capacity):
        self.cache = cache 
        self.graph = None
        self.capacity = capacity # cache capacity
        self.prefill_done = False # whether prefill has been completed

def init_graph(evaluator):
    """Initialize CUDA graph state and replace target model forward pass."""
    evaluator.states = {} # dictionary that maps cache capacities to TargetGraphState objects
    evaluator.original_forward = evaluator.target_model.forward # store original target forward pass
    evaluator.target_model.forward = evaluator.graph_forward # assign CUDA graph forward pass as the target model's forward pass

def prepare_cache(evaluator, input_ids):
    """Prepare evaluator's KV cache and CUDA graph state."""
    required = input_ids.shape[1] + evaluator.args.max_new_tokens + evaluator.max_proposal_tokens + 1 # required cache capacity
    capacity = max(1024, math.ceil(required / 512) * 512) # round capacity up to nearest multiple of 512, with minimum of 1024

    # if no state has been saved for this capacity
    if capacity not in evaluator.states:
        # create new KV cache and CUDA graph state
        cache = CroppableStaticCache(config=evaluator.target_model.config, max_cache_len=capacity)
        # populate states dictionary
        state = TargetGraphState(cache, capacity)
        state.all_positions = torch.arange(capacity, device=evaluator.device)[None] # position IDs for AR baseline
        evaluator.states[capacity] = state

    evaluator.state = evaluator.states[capacity] # select state for this capacity
    evaluator.state.cache.reset() # clear out KV cache contents
    evaluator.state.prefill_done = False # reset prefill flag

class GraphDSparkEvaluator(Qwen3DSparkEvaluator):
    """
    Optimized evaluator for DSpark and DFlash.
    Key difference is that CUDA graphs are used for target verification.
    """

    # load and build the target, draft, and tokenizer
    def build_models(self):
        target = Qwen3ForCausalLM.from_pretrained(self.args.target_name_or_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(self.device).eval().requires_grad_(False)
        draft = self.draft_model_cls.from_pretrained(self.args.draft_name_or_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(self.device).eval().requires_grad_(False)
        tokenizer = AutoTokenizer.from_pretrained(self.args.target_name_or_path)
        return target, draft, tokenizer

    def __init__(self, local_rank, args):
        super().__init__(local_rank, args) # initialize the default DSpark evaluator
        self.confidence_head_recorder = None # disable confidence head stats
        init_graph(self)

    # generate one response
    @torch.inference_mode()
    def generate_one_sample(self, *, input_ids, stop_token_ids):
        prepare_cache(self, input_ids)
        # replace dynamic cache with this static cache
        original_cache_cls = base.DynamicCache
        base.DynamicCache = lambda *a, **kw: self.state.cache

        try:
            # generate response
            return super().generate_one_sample(input_ids=input_ids, stop_token_ids=stop_token_ids)
        finally:
            # restore reference to original dynamic cache
            base.DynamicCache = original_cache_cls

    # capture CUDA graph
    def capture(self, kwargs, start):
        """
        Capture CUDA graph.

        Notes:
        - eval.py works with evaluator that inherited from the base evaluator, and calls .evaluate() to run the entire eval
        - .evaluate() calls generate_one_sample() to generate each response, which calls verify_draft_tokens() to run the target verification forward pass on draft tokens
        - verify_draft_tokens() calls target_model() to run the target model forward pass, which is now reassigned as graph_forward(), which runs the CUDA graph forward pass
        - graph_forward() calls capture() to capture the CUDA graph if missing, which populates the graph attribute of the evaluator's state attribute (TargetGraphState object)
        - capture() populates graph_kwargs with args needed for original target forward pass, using persistent attributes of the evaluator's state attribute, then captures CUDA graph
        - in subsequent rounds, graph_forward() updates these attributes using new kwargs contents, then replays the graph which uses these attributes going forward
        - we use these persistent attributes since CUDA graphs work off of specific tensor memory addresses
        """

        s = self.state # graph state

        # copy input args to persistent state attributes
        s.tokens = kwargs["input_ids"].clone() # token ids of verification block 
        s.positions = kwargs["position_ids"].clone() # absolute position ids of verification block
        s.key_positions = torch.arange(s.capacity, device=self.device) # position ids for kv cache
        s.mask = s.key_positions[None, None, None, :] <= s.positions[:, None, :, None] # causal attention mask
        
        # args to pass into forward pass, using class attributes
        graph_kwargs = dict(kwargs, input_ids=s.tokens, position_ids=s.positions, attention_mask={"full_attention": s.mask}, past_key_values=s.cache)

        # create stream and wait for all previous ops
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))

        # warm up
        with torch.cuda.stream(stream):
            for _ in range(3):
                s.cache.crop(start)
                self.original_forward(**graph_kwargs)
            s.cache.crop(start) # reset logical cache length

        stream.synchronize()
        s.graph = torch.cuda.CUDAGraph() # initialize CUDA graph

        # capture CUDA graph
        with torch.cuda.graph(s.graph, stream=stream):
            # call original forward pass with persistent state attributes
            s.output = self.original_forward(**graph_kwargs)

        torch.cuda.current_stream(self.device).wait_stream(stream) # wait for ops on capture stream to finish

    @torch.inference_mode()
    def graph_forward(self, **kwargs):
        """
        Forward pass with CUDA graph.
        Update the persistent attributes of the evaluator's state attribute, then replay CUDA graph. 
        Capture graph if state's graph attribute is None.
        """

        s = self.state
        kwargs["past_key_values"] = s.cache # update kwargs kv cache for eager forward pass

        # use original forward pass for prefill
        if not s.prefill_done: 
            s.prefill_done = True 
            return self.original_forward(**kwargs) 

        start = int(kwargs["position_ids"][0, 0].item()) # starting position of verification block

        # use original forward pass if verification block length differs
        if kwargs["input_ids"].shape[1] != self.max_proposal_tokens + 1:
            s.cache.crop(start)
            return self.original_forward(**kwargs)

        # capture CUDA graph if not yet captured
        if s.graph is None:
            self.capture(kwargs, start)

        # update state attributes
        s.tokens.copy_(kwargs["input_ids"])
        s.positions.copy_(kwargs["position_ids"])
        s.mask.copy_(s.key_positions[None, None, None, :] <= s.positions[:, None, :, None])
        s.cache.crop(start)

        # replay graph
        s.graph.replay()

        return s.output

class GraphEagle3Evaluator(Qwen3Eagle3Evaluator):
    """Optimized evaluator for Eagle3."""

    # reuse DSpark's target CUDA graph implementation
    capture = GraphDSparkEvaluator.capture
    graph_forward = GraphDSparkEvaluator.graph_forward

    # load and build models
    def build_models(self):
        target, draft, tokenizer = GraphDSparkEvaluator.build_models(self)
        draft.target_layer_ids = [int(x) for x in draft.target_layer_ids]
        return target, draft, tokenizer

    def __init__(self, local_rank, args):
        super().__init__(local_rank, args) # initialize the default evaluator
        init_graph(self)

    # generate one response
    @torch.inference_mode()
    def generate_one_sample(self, *, input_ids, stop_token_ids):
        prepare_cache(self, input_ids)
        s = self.state

        original = base.DynamicCache
        base.DynamicCache = lambda *a, **kw: s.cache

        try:
            return super().generate_one_sample(
                input_ids=input_ids,
                stop_token_ids=stop_token_ids
            )
        finally:
            base.DynamicCache = original

class GraphAREvaluator(eval_ar.AREvaluator):

    capture = GraphDSparkEvaluator.capture

    def build_models(self):
        target = Qwen3ForCausalLM.from_pretrained(self.args.target_name_or_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(self.device).eval().requires_grad_(False)
        tokenizer = AutoTokenizer.from_pretrained(self.args.target_name_or_path)
        return target, None, tokenizer

    def __init__(self, local_rank, args):
        super().__init__(local_rank, args) # initialize the default Evaluator
        init_graph(self)

    @torch.inference_mode()
    def generate_one_sample(self, *, input_ids, stop_token_ids):
        """Generate one response."""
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
        """AR baseline forward pass with CUDA graph."""

        s = self.state
        start = self.position # starting position of current input block (0 at prefill, absolute position of last generated token at decode)
        length = kwargs["input_ids"].shape[1] # either prompt length at prefill or 1 at decode
        self.position += length # increment position for next round

        # update kwargs for forward pass
        kwargs["position_ids"] = s.all_positions[:, start:start + length]
        kwargs["past_key_values"] = s.cache 

        # use original forward pass for prefill
        if not s.prefill_done:
            s.prefill_done = True
            return self.original_forward(**kwargs)

        # capture CUDA graph if not yet captured
        if s.graph is None:
            self.capture(kwargs, start)

        # update state attributes
        s.tokens.copy_(kwargs["input_ids"])
        s.positions.copy_(kwargs["position_ids"])
        s.mask.copy_(s.key_positions[None, None, None, :] <= s.positions[:, None, :, None])
        s.cache.crop(start)

        # replay graph
        s.graph.replay()
        return s.output
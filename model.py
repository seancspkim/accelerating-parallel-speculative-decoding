"""
Accelerated parallel speculative decoding.
Use speculative refinement to skip critical path refinement in most cases.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from deepspec.modeling.dspark.common import extract_context_feature
import copy
from torch.profiler import record_function

BLOCK = 7
LAYERS = [1, 9, 17, 25, 33]
dtype = torch.bfloat16

# speculator model for speculative refinement
class Speculator(nn.Module):

    def __init__(self, d_model=4096, n_head=32, dropout=0.0):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model, eps=1e-6)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_head, dropout=dropout, batch_first=True)
        self.norm2 = nn.RMSNorm(d_model, eps=1e-6)
        self.register_buffer("causal_mask", None, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
        )
        nn.init.normal_(self.attn.out_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.attn.out_proj.bias)
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.mlp[-1].bias)

    @classmethod
    def from_pretrained(cls, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls()
        model.load_state_dict(ckpt["model"])
        return model

    def forward(self, x):
        # x: live hidden state of target to condition on
        x = x.unsqueeze(0) # (1, BLOCK + 1, d_model)
        h = self.norm1(x)
        if self.causal_mask is not None:
            attn_mask = self.causal_mask
        else:
            attn_mask = torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool).triu(1)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x.squeeze(0) # (BLOCK + 1, d_model)

# parallel speculative decoding with speculative refinement
class AcceleratedPSD(nn.Module):

    def __init__(self, target_model, draft_model, speculator_model):
        super().__init__()
        # -----------------------------------------------------------------------------
        # setup

        # models
        self.target_model = target_model
        self.draft_model = draft_model
        self.draft_model.config._attn_implementation = "sdpa"
        self.speculator_model = speculator_model
        self.target_norm = copy.deepcopy(self.target_model.model.norm).eval().requires_grad_(False)
        self.target_lm_head = copy.deepcopy(self.target_model.lm_head).eval().requires_grad_(False)
        self.eager_draft = os.getenv("EAGER_DRAFT") == "1"

        # device
        self.target_device = torch.device("cuda:0")
        self.draft_device = torch.device("cuda:1")
        self.target_model.to(self.target_device)
        self.draft_model.to(self.draft_device)
        self.speculator_model.to(self.draft_device)
        self.target_norm.to(self.draft_device)
        self.target_lm_head.to(self.draft_device)

        # streams
        self.target_stream = torch.cuda.Stream(device=self.target_device)
        self.draft_stream = torch.cuda.Stream(device=self.draft_device)
        self.speculator_stream = torch.cuda.Stream(device=self.draft_device)
        self.verification_stream = torch.cuda.Stream(device=self.draft_device)
        self.transfer_stream = torch.cuda.Stream(device=self.target_device) # for transferring hidden states from target to speculator
        self.h_target_live_event = torch.cuda.Event(external=True) # event to signal when hidden states for speculator are ready
        self.h_target_live_src = None # stores live hidden state on target device
        self.h_target_live_dst = None # stores live hidden state on draft device

        # CUDA graphs
        self.target_graph = None
        self.draft_graph = None
        self.speculator_graph = None
        self.fallback_graph = None # fallback refinement on critical path

        # cache
        self.target_cache = None # target's kv cache
        self.target_cache_capacity = 0 # max capacity
        self.static_context_kv = None # draft's kv cache
        self.cached_context_len = 0 # length of context already cached

        # profiler
        self.profiler = None

    # -----------------------------------------------------------------------------
    # PSD operations

    def get_h_target_live(self, hidden_states):
        """Get the live hidden state of target for speculative refinement."""
        self.h_target_live_src = hidden_states[:, :BLOCK + 1, :]
        self.h_target_live_event.record(self.target_stream) # signal ready

    @torch.inference_mode()
    def prefill(self, target_model, prefix, cache):
        self.cached_context_len = 0
        with record_function("target_prefill"):
            prefill = target_model(input_ids=prefix, past_key_values=cache, use_cache=True, output_hidden_states=True)
            h = extract_context_feature(prefill.hidden_states, LAYERS) # for first draft
        del prefill
        return h
    
    def get_queries(self, verify_idx):
        """Get absolute query indices (verification block and new draft positions for every possible verification outcome)."""
        verification_block = list(range(verify_idx, verify_idx + BLOCK + 1))
        q_indices = verification_block
        for accept_count in range(BLOCK + 1):
            bonus_idx = verify_idx + accept_count + 1
            new_draft_indices = list(range(bonus_idx, bonus_idx + BLOCK)) # logits at bonus_idx predicts the first token of new draft block
            q_indices.extend(new_draft_indices)
        return q_indices

    def get_attention_mask(self):
        """Create an attention mask with causal attention up to the end of verification block and bidirectional attention among new draft positions."""
        n_q = BLOCK + 1 + (BLOCK + 1) * BLOCK
        ctx_len = self.static_context_kv[0][0].shape[-2]
        n_kv = ctx_len + n_q # context and queries
        draft_idx = BLOCK + 1 # relative to verification block
        q = torch.arange(n_q, device=self.draft_device)[:, None] 
        kv = torch.arange(n_kv, device=self.draft_device)[None, :]
        accept_count = ((q - draft_idx) // BLOCK).clamp(max=BLOCK) # which verification outcome does this query correspond to?
        branch_idx = draft_idx + accept_count * BLOCK # start index of the corresponding outcome branch
        mask = (
            (kv < self.static_verification_idx) | # attend to all preceding valid context
            ((q < draft_idx) & (kv >= ctx_len) & (kv <= ctx_len + q)) | # causal attention within verification block
            # bidirectional attention among new draft positions
            ((q >= draft_idx) & (kv >= ctx_len + branch_idx) & (kv < ctx_len + branch_idx + BLOCK)) | # query is in a new draft position and kv is within the corresponding outcome branch
            # causal attention on accepted verification prefix
            ((q >= draft_idx) & (kv >= ctx_len) & (kv <= ctx_len + accept_count)) # query is in a new draft position and kv is within the accepted verification prefix
        )
        return mask[None, None, :, :]

    def get_first_attention_mask(self, q_indices):
        """Create attention mask for first draft (without multiple branches)."""
        end_of_prompt_idx = q_indices[0]
        n_q = BLOCK
        n_kv = end_of_prompt_idx + n_q
        q = torch.arange(n_q, device=self.draft_device)[:, None]
        kv = torch.arange(n_kv, device=self.draft_device)[None, :]
        mask = ((kv <= end_of_prompt_idx) | (q > 0)) # causal attention up to end of prompt and bidirectional attention among draft positions
        return mask[None, None, :, :]

    @torch.inference_mode()
    def refinement(self, h_backbone, unrefined_logits, prev_token):
        """Run markov refinement initially conditioning on prev_token."""
        with record_function("markov_refinement"):
            draft_tokens, draft_logits = self.draft_model.sample_draft_tokens(unrefined_logits, first_prev_token_ids=prev_token.reshape(-1), hidden_states=h_backbone, temperature=1.0)
            draft_probs = torch.softmax(draft_logits.float(), dim=-1)
        return draft_tokens, draft_probs

    def first_draft(self, h, prev_token, end_of_prompt_idx):
        """Generate the first draft."""
        draft_placeholders = torch.full((1, BLOCK - 1), self.draft_model.mask_token_id, device=self.draft_device, dtype=torch.long)
        q = torch.cat([prev_token, draft_placeholders], dim=1)
        q_embd = self.draft_model.embed_tokens(q)
        q_indices = list(range(end_of_prompt_idx, end_of_prompt_idx + BLOCK))
        all_indices = torch.arange(end_of_prompt_idx + BLOCK, device=self.draft_device)[None]
        with record_function("first_draft"):
            attn_mask = self.get_first_attention_mask(q_indices)
            h_backbone = self.draft_model._forward_backbone(position_ids=all_indices, attention_mask=attn_mask, noise_embedding=q_embd, target_hidden_states=h)
            unrefined_logits = self.draft_model.compute_logits(h_backbone)
            draft_tokens, draft_probs = self.refinement(h_backbone, unrefined_logits, prev_token)
        return draft_tokens, draft_probs
    
    def accept_rule(self, target_probs, draft_probs, proposed_token, sample_replacement=True):
        """Apply accept/reject rule (for speculative refinement)."""
        p = target_probs[0, proposed_token]
        q = draft_probs[0, proposed_token]
        a = (p / q).clamp(max=1.0) # accept with probability a
        if (torch.rand(1, device=self.draft_device) < a).item():
            # enter if block with probability a
            return True, None, None # accept
        # if reject, generate residual distribution and sample replacement token from it
        r = torch.clamp(target_probs - draft_probs, min=0.0) 
        r_sum = r.sum()
        r = r / torch.where(r_sum > 0, r_sum, torch.ones_like(r_sum))
        if sample_replacement:
            replacement_token = torch.multinomial(r, 1).squeeze(1)
        else:
            replacement_token = None
        return False, replacement_token, r # reject

    @torch.inference_mode()
    def verification(self, target_probs, draft_probs, draft_tokens):
        """Target verification on draft tokens."""
        p = target_probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
        q = draft_probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
        a = (p / q).clamp(max=1.0)
        accept_outcomes = torch.rand_like(a) < a
        accept_count = int(accept_outcomes.long().cumprod(dim=1).sum().item())
        if accept_count == BLOCK:
            return BLOCK, None, True # all accept
        # if not all accept, generate residual distribution
        r = torch.clamp(target_probs[:, accept_count, :] - draft_probs[:, accept_count, :], min=0.0)
        r_sum = r.sum()
        r = r / torch.where(r_sum > 0, r_sum, torch.ones_like(r_sum))
        return accept_count, r, False

    @torch.inference_mode()
    def speculative_refine(self, h_backbone, unrefined_logits, h_target_live, draft_probs):
        """Speculatively precompute refinement on draft representations."""
        with torch.autocast(device_type="cuda", dtype=dtype):
            with record_function("speculator_forward"):
                h_speculator = self.speculator_model(h_target_live.squeeze(0).to(dtype)) # predict final target hidden states
                speculator_logits = self.target_lm_head(self.target_norm(h_speculator)) # apply frozen target RMS norm and LM head
        with record_function("speculator_sample_cond_tokens"):
            speculator_probs = F.softmax(speculator_logits.float(), dim=-1) 
            p_pred = speculator_probs[:BLOCK] # p_pred for residual (reject positions)
            p_pred_bonus = speculator_probs[BLOCK:BLOCK+1] 
            r_pred = (p_pred - draft_probs.squeeze(0)).clamp_min(0.0) # predicted residual distribution
            r_pred_sum = r_pred.sum(dim=-1, keepdim=True)
            r_pred = torch.where(r_pred_sum > 0, r_pred / r_pred_sum.clamp_min(1e-30), p_pred)
            speculator_probs = torch.cat([r_pred, p_pred_bonus], dim=0) # the distribution to sample our conditioning tokens from (for early refinement)
            cond_tokens = torch.multinomial(speculator_probs, 1).squeeze(-1) # sample conditioning tokens
        with record_function("speculative_markov_refinement"):
            draft_tokens, draft_probs = self.refinement(h_backbone, unrefined_logits, cond_tokens) # precompute refinement
        return draft_tokens, draft_probs, speculator_probs, cond_tokens

    def verify_speculation(self, accept_count, draft_tokens, draft_probs, speculator_probs, cond_tokens, h_backbone, unrefined_logits, target_residual=None, bonus_probs=None):
        """Verify speculative refinement and finalize draft."""
        branch = slice(accept_count, accept_count+1)
        if accept_count < BLOCK:
            with record_function("verify_speculation_reject_branch"):
                accepted, replacement, residual = self.accept_rule(target_residual, speculator_probs[branch], cond_tokens[branch])
        else:
            with record_function("verify_speculation_all_accept_branch"):
                accepted, replacement, residual = self.accept_rule(bonus_probs, speculator_probs[branch], cond_tokens[branch])
        if accepted:
            # done :)
            return draft_tokens[branch], draft_probs[branch], cond_tokens[branch], True 
        else:
            # fallback refinement on critical path
            with record_function("fallback_refinement"):
                draft_tokens, draft_probs = self.replay_fallback_graph(h_backbone[branch], unrefined_logits[branch], replacement)
            return draft_tokens, draft_probs, replacement, False
    
    # -----------------------------------------------------------------------------
    # CUDA graphs

    @torch.inference_mode()
    def capture_target_graph(self, cache, verification_idx, verification_block):
        """Capture target model's verification forward pass."""
        self.static_verification_block = verification_block.clone()
        self.static_verification_indices = torch.arange(BLOCK + 1, device=self.target_device).unsqueeze(0) + verification_idx
        self.static_kv_indices = torch.arange(cache.layers[0].keys.shape[-2], device=self.target_device)
        self.static_attn_mask = (self.static_kv_indices[None, None, None, :] <= self.static_verification_indices[:, None, :, None]) # causal attention
        def target_forward():
            target_output = self.target_model(
                input_ids=self.static_verification_block,
                position_ids=self.static_verification_indices,
                attention_mask={"full_attention": self.static_attn_mask},
                past_key_values=cache,
                use_cache=True,
                output_hidden_states=True,
                get_h_target_live=self.get_h_target_live,
            )
            target_probs = F.softmax(target_output.logits.float(), dim=-1)
            return target_output, target_probs
        # warmup
        with torch.cuda.stream(self.target_stream):
            for _ in range(3):
                # reset kv cache write position
                for layer in cache.layers:
                    layer.cumulative_length.fill_(verification_idx)
                target_forward()
            # reset kv cache write position
            for layer in cache.layers:
                layer.cumulative_length.fill_(verification_idx)
        self.target_stream.synchronize()
        self.target_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.target_graph, stream=self.target_stream):
            self.static_target_output, self.static_target_probs = target_forward()

    @torch.inference_mode()
    def replay_target_graph(self, cache, verification_idx, verification_block):
        """Replay the captured target CUDA graph."""
        # capture graph if not yet captured
        if self.target_graph is None:
            self.capture_target_graph(cache, verification_idx, verification_block) 
        # update buffers
        self.static_verification_block.copy_(verification_block)
        self.static_verification_indices.copy_(torch.arange(BLOCK + 1, device=self.target_device)[None] + verification_idx)
        self.static_attn_mask.copy_(
            self.static_kv_indices[None, None, None, :]
            <= self.static_verification_indices[:, None, :, None]
        )
        # reset kv cache write position
        for layer in cache.layers:
            layer.cumulative_length.fill_(verification_idx)
        # replay captured CUDA graph with updated buffers and return outputs
        self.target_graph.replay()
        return self.static_target_output, self.static_target_probs

    @torch.inference_mode()
    def update_context_kv(self, h_target, verification_idx):
        """Update kv cache with new context hidden states."""
        start = self.cached_context_len
        end = verification_idx
        if start == end:
            return
        with record_function("context_kv_update"):
            new_h = h_target[:, start:end, :]
            new_indices = self.static_context_indices[start:end].unsqueeze(0)
            new_kv = self.draft_model.project_context(new_h, new_indices)
            # update static context kv cache
            for (static_k, static_v), (new_k, new_v) in zip(self.static_context_kv, new_kv):
                static_k[:, :, start:end, :].copy_(new_k)
                static_v[:, :, start:end, :].copy_(new_v)
        self.cached_context_len = end

    @torch.inference_mode()
    def capture_draft_graph(self, cache, verification_idx, draft_spine, h_target):
        """Capture draft graph."""
        ctxlen = cache.layers[0].keys.shape[-2]
        self.static_context_kv = tuple(
            (
                torch.zeros((1, layer.self_attn.num_key_value_heads, ctxlen, layer.self_attn.head_dim), device=self.draft_device, dtype=h_target.dtype),
                torch.zeros((1, layer.self_attn.num_key_value_heads, ctxlen, layer.self_attn.head_dim), device=self.draft_device, dtype=h_target.dtype),
            )
            for layer in self.draft_model.layers
        )
        self.cached_context_len = 0

        self.static_draft_spine = draft_spine.clone()
        self.static_verification_idx = torch.tensor(verification_idx, device=self.draft_device, dtype=torch.long)
        self.static_context_indices = torch.arange(ctxlen, device=self.draft_device)
        self.static_query_offsets = torch.tensor(self.get_queries(0), device=self.draft_device, dtype=torch.long)
        self.static_placeholders = torch.full((1, (BLOCK + 1) * BLOCK), self.draft_model.mask_token_id, device=self.draft_device, dtype=torch.long)

        self.update_context_kv(h_target, verification_idx)

        if os.getenv("EAGER_DRAFT") == "1":
            return

        # warmup
        with torch.cuda.stream(self.draft_stream):
            for _ in range(3):
                self.draft_forward()

        self.draft_stream.synchronize()

        # capture graph
        self.draft_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.draft_graph, stream=self.draft_stream):
            self.static_draft_h, self.static_draft_logits = self.draft_forward()

    def draft_forward(self):
        q = torch.cat([self.static_draft_spine, self.static_placeholders], dim=1)
        q_embd = self.draft_model.embed_tokens(q)
        q_indices = (self.static_query_offsets + self.static_verification_idx).unsqueeze(0)
        with record_function("mdflash_attention_mask"):
            attn_mask = self.get_attention_mask()
        with record_function("draft_backbone_forward"):
            h_backbone = self.draft_model._forward_backbone(position_ids=q_indices, attention_mask=attn_mask, noise_embedding=q_embd, context_kv=self.static_context_kv)
        h_backbone = h_backbone[:, BLOCK + 1:]
        with record_function("draft_compute_logits"):
            unrefined_logits = self.draft_model.compute_logits(h_backbone)
        with record_function("reshape_draft_outputs"):
            h_backbone = h_backbone.reshape(BLOCK + 1, BLOCK, -1)
            unrefined_logits = unrefined_logits.reshape(BLOCK + 1, BLOCK, -1)
        return h_backbone, unrefined_logits

    @torch.inference_mode()
    def replay_draft_graph(self, cache, verification_idx, draft_spine, h_target):
        """Replay draft graph."""
        eager = os.getenv("EAGER_DRAFT") == "1"
        if eager:
            if self.static_context_kv is None:
                self.capture_draft_graph(cache, verification_idx, draft_spine, h_target)
        elif self.draft_graph is None:
            self.capture_draft_graph(cache, verification_idx, draft_spine, h_target)
        self.static_draft_spine.copy_(draft_spine)
        self.static_verification_idx.fill_(verification_idx)
        self.update_context_kv(h_target, verification_idx)
        if eager:
            return self.draft_forward()
        self.draft_graph.replay()
        return self.static_draft_h, self.static_draft_logits

    @torch.inference_mode()
    def capture_speculator_graph(self, h_backbone, unrefined_logits, h_target_live, draft_probs):
        """Capture speculator graph."""
        self.static_h_target_live = h_target_live.clone()
        self.static_speculator_draft_probs = draft_probs.clone()

        def spec_forward():
            return self.speculative_refine(h_backbone, unrefined_logits, self.static_h_target_live, self.static_speculator_draft_probs)

        # warmup
        with torch.cuda.stream(self.speculator_stream):
            for _ in range(3):
                spec_forward()

        self.speculator_stream.synchronize()

        # capture speculator  graph
        self.speculator_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.speculator_graph, stream=self.speculator_stream):
            self.static_speculator_outputs = spec_forward()

    @torch.inference_mode()
    def replay_speculator_graph(self, h_backbone, unrefined_logits, h_target_live, draft_probs):
        """Replay speculator graph."""
        if os.getenv("EAGER_DRAFT") == "1":
            return self.speculative_refine(h_backbone, unrefined_logits, h_target_live, draft_probs)
        if self.speculator_graph is None:
            self.capture_speculator_graph(h_backbone, unrefined_logits, h_target_live, draft_probs)
        self.static_h_target_live.copy_(h_target_live)
        self.static_speculator_draft_probs.copy_(draft_probs)
        self.speculator_graph.replay()
        return self.static_speculator_outputs

    @torch.inference_mode()
    def capture_fallback_graph(self, h_backbone, unrefined_logits, cond_token):
        """Capture fallback refinement graph."""
        self.static_fallback_h_backbone = h_backbone.clone()
        self.static_fallback_unrefined_logits = unrefined_logits.clone()
        self.static_fallback_cond_token = cond_token.reshape(-1).clone()
        def fallback_forward():
            return self.refinement(self.static_fallback_h_backbone, self.static_fallback_unrefined_logits, self.static_fallback_cond_token)

        # warmup
        with torch.cuda.stream(self.speculator_stream):
            for _ in range(3):
                fallback_forward()
        self.speculator_stream.synchronize()

        # capture fallback refinement graph
        self.fallback_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.fallback_graph, stream=self.speculator_stream):
            self.static_fallback_tokens, self.static_fallback_probs = fallback_forward()

    @torch.inference_mode()
    def replay_fallback_graph(self, h_backbone, unrefined_logits, cond_token):
        """Replay fallback refinement graph."""
        if os.getenv("EAGER_DRAFT") == "1":
            return self.refinement(h_backbone, unrefined_logits, cond_token)
        if self.fallback_graph is None:
            self.capture_fallback_graph(h_backbone, unrefined_logits, cond_token)
        self.static_fallback_h_backbone.copy_(h_backbone)
        self.static_fallback_unrefined_logits.copy_(unrefined_logits)
        self.static_fallback_cond_token.copy_(cond_token.reshape(-1))
        self.fallback_graph.replay()
        return self.static_fallback_tokens, self.static_fallback_probs

    # -----------------------------------------------------------------------------
    # One round of parallel speculative decoding

    @torch.inference_mode()
    def forward(self, cache, verification_idx, verification_block, draft_probs, h_target):
        """One round of parallel speculative decoding."""
        # setup and ensure that previous round is done
        verification_block_target_device = verification_block.to(self.target_device)
        verification_block_draft_device = verification_block.to(self.draft_device)
        draft_probs = draft_probs.to(self.draft_device)
        self.target_stream.wait_stream(torch.cuda.current_stream(self.target_device))
        self.draft_stream.wait_stream(torch.cuda.current_stream(self.draft_device))
        self.speculator_stream.wait_stream(torch.cuda.current_stream(self.draft_device))
        self.verification_stream.wait_stream(torch.cuda.current_stream(self.draft_device))

        # target verification
        with torch.cuda.stream(self.target_stream):
            with record_function("target_forward"):
                target_output, target_probs = self.replay_target_graph(cache, verification_idx, verification_block_target_device)

        # parallel draft backbone
        with torch.cuda.stream(self.draft_stream):
            with record_function("parallel_draft_backbone"):
                h_backbone, unrefined_logits = self.replay_draft_graph(cache, verification_idx, verification_block_draft_device, h_target)

        # speculative refinement
        with torch.cuda.stream(self.speculator_stream):
            # wait for live target hidden states        
            with torch.cuda.stream(self.transfer_stream):
                self.transfer_stream.wait_event(self.h_target_live_event)
                with record_function("h_target_live_transfer"):
                    self.h_target_live_dst = self.h_target_live_src.to(self.draft_device, non_blocking=True)
            self.speculator_stream.wait_stream(self.transfer_stream) # wait for transfer to finish
            self.speculator_stream.wait_stream(self.draft_stream) # wait for backbone to finish
            with record_function("speculative_refinement"):
                speculator_draft_tokens, speculator_draft_probs, speculator_probs, speculator_cond_tokens = self.replay_speculator_graph(h_backbone, unrefined_logits, self.h_target_live_dst, draft_probs)
            # verification outcome
            with torch.cuda.stream(self.verification_stream):
                self.verification_stream.wait_stream(self.target_stream) # wait for target to finish
                target_probs = target_probs.to(self.draft_device)
                with record_function("verification"):
                    accept_count, target_residual, all_accepted = self.verification(target_probs[:, :BLOCK, :], draft_probs, verification_block_draft_device[:, 1:])
                bonus_probs = target_probs[:, BLOCK, :] if all_accepted else None
            
            self.speculator_stream.wait_stream(self.verification_stream) # wait for verification outcome
            with torch.cuda.stream(self.verification_stream):
                h_new = extract_context_feature(target_output.hidden_states, LAYERS)[:, :accept_count + 1, :].to(self.draft_device)
                h_target = torch.cat([h_target, h_new], dim=1)
            
            # verify speculation
            with record_function("verify_speculation"):
                new_draft_tokens, new_draft_probs, bonus_or_replacement, skipped = (
                    self.verify_speculation(accept_count, speculator_draft_tokens, speculator_draft_probs, speculator_probs, speculator_cond_tokens, h_backbone, unrefined_logits,
                        target_residual=target_residual, bonus_probs=bonus_probs
                    )
                )
            
            # prepare next verification block
            new_verification_block = torch.cat([bonus_or_replacement.reshape(1, 1), new_draft_tokens], dim=1)
            new_draft_probs = new_draft_probs.clone()

        # wait for all PSD ops to finish before returning outputs
        torch.cuda.current_stream(self.draft_device).wait_stream(self.speculator_stream)
        torch.cuda.current_stream(self.draft_device).wait_stream(self.verification_stream)
        torch.cuda.current_stream(self.target_device).wait_stream(self.target_stream)

        return new_verification_block, new_draft_probs, h_target, accept_count, skipped
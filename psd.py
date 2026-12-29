"""Vanilla parallel speculative decoding without speculative refinement."""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from deepspec.modeling.dspark.common import extract_context_feature
from torch.profiler import record_function

BLOCK = 7
LAYERS = [1, 9, 17, 25, 33]
dtype = torch.bfloat16

class PSD(nn.Module):

    def __init__(self, target_model, draft_model):
        super().__init__()

        self.target_model = target_model
        self.draft_model = draft_model
        self.draft_model.config._attn_implementation = "sdpa"

        self.target_device = torch.device("cuda:0")
        self.draft_device = torch.device("cuda:1")
        self.target_model.to(self.target_device)
        self.draft_model.to(self.draft_device)

        self.target_stream = torch.cuda.Stream(device=self.target_device)
        self.draft_stream = torch.cuda.Stream(device=self.draft_device)
        self.verification_stream = torch.cuda.Stream(device=self.draft_device)

        self.target_graph = None
        self.draft_graph = None
        self.fallback_graph = None 

        self.target_cache = None 
        self.target_cache_capacity = 0
        self.static_context_kv = None
        self.cached_context_len = 0 

    @torch.inference_mode()
    def prefill(self, target_model, prefix, cache):
        """ Prefill """
        self.cached_context_len = 0
        with record_function("target_prefill"):
            prefill = target_model(input_ids=prefix, past_key_values=cache, use_cache=True, output_hidden_states=True)
            h = extract_context_feature(prefill.hidden_states, LAYERS)
        del prefill
        return h

    def get_queries(self, verify_idx):
        """ Get absolute query indices (verification block and new draft positions for every possible verification outcome) """
        verification_block = list(range(verify_idx, verify_idx + BLOCK + 1))
        q_indices = verification_block
        for accept_count in range(BLOCK + 1):
            bonus_idx = verify_idx + accept_count + 1
            new_draft_indices = list(range(bonus_idx, bonus_idx + BLOCK))
            q_indices.extend(new_draft_indices)
        return q_indices

    def get_attention_mask(self):
        """ Creates an attention mask with causal attention up to the end of verification block and bidirectional attention among new draft positions """
        n_q = BLOCK + 1 + (BLOCK + 1) * BLOCK
        ctx_len = self.static_context_kv[0][0].shape[-2]
        n_kv = ctx_len + n_q
        draft_idx = BLOCK + 1
        q = torch.arange(n_q, device=self.draft_device)[:, None] 
        kv = torch.arange(n_kv, device=self.draft_device)[None, :]
        accept_count = ((q - draft_idx) // BLOCK).clamp(max=BLOCK)
        branch_idx = draft_idx + accept_count * BLOCK
        mask = (
            (kv < self.static_verification_idx) |
            ((q < draft_idx) & (kv >= ctx_len) & (kv <= ctx_len + q)) |
            ((q >= draft_idx) & (kv >= ctx_len + branch_idx) & (kv < ctx_len + branch_idx + BLOCK)) |
            ((q >= draft_idx) & (kv >= ctx_len) & (kv <= ctx_len + accept_count))
        )
        return mask[None, None, :, :]

    def get_first_attention_mask(self, q_indices):
        """ Create attention mask for first draft (without multiple branches) """
        end_of_prompt_idx = q_indices[0]
        n_q = BLOCK
        n_kv = end_of_prompt_idx + n_q
        q = torch.arange(n_q, device=self.draft_device)[:, None]
        kv = torch.arange(n_kv, device=self.draft_device)[None, :]
        mask = ((kv <= end_of_prompt_idx) | (q > 0))
        return mask[None, None, :, :]

    @torch.inference_mode()
    def refinement(self, h_backbone, unrefined_logits, prev_token):
        """ Run markov refinement initially conditioning on prev_token """
        with record_function("markov_refinement"):
            draft_tokens, draft_logits = self.draft_model.sample_draft_tokens(unrefined_logits, first_prev_token_ids=prev_token.reshape(-1), hidden_states=h_backbone, temperature=1.0)
            draft_probs = torch.softmax(draft_logits.float(), dim=-1)
        return draft_tokens, draft_probs

    def first_draft(self, h, prev_token, end_of_prompt_idx):
        """ Generate the first draft """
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

    @torch.inference_mode()
    def verification(self, target_probs, draft_probs, draft_tokens):
        """ Target verification on draft tokens """
        p = target_probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
        q = draft_probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
        a = (p / q).clamp(max=1.0)
        accept_outcomes = torch.rand_like(a) < a
        accept_count = int(accept_outcomes.long().cumprod(dim=1).sum().item())
        if accept_count == BLOCK:
            return BLOCK, None, True
        r = torch.clamp(target_probs[:, accept_count, :] - draft_probs[:, accept_count, :], min=0.0)
        r_sum = r.sum()
        r = r / torch.where(r_sum > 0, r_sum, torch.ones_like(r_sum))
        return accept_count, r, False

    @torch.inference_mode()
    def capture_target_graph(self, cache, verification_idx, verification_block):
        """ Capture target model's verification forward pass """
        self.static_verification_block = verification_block.clone()
        self.static_verification_indices = torch.arange(BLOCK + 1, device=self.target_device).unsqueeze(0) + verification_idx
        self.static_kv_indices = torch.arange(cache.layers[0].keys.shape[-2], device=self.target_device)
        self.static_attn_mask = (self.static_kv_indices[None, None, None, :] <= self.static_verification_indices[:, None, :, None])
        def target_forward():
            target_output = self.target_model(
                input_ids=self.static_verification_block,
                position_ids=self.static_verification_indices,
                attention_mask={"full_attention": self.static_attn_mask},
                past_key_values=cache,
                use_cache=True,
                output_hidden_states=True,
            )
            target_probs = F.softmax(target_output.logits.float(), dim=-1)
            return target_output, target_probs
        with torch.cuda.stream(self.target_stream):
            for _ in range(3):
                for layer in cache.layers:
                    layer.cumulative_length.fill_(verification_idx)
                target_forward()
            for layer in cache.layers:
                layer.cumulative_length.fill_(verification_idx)
        self.target_stream.synchronize()
        self.target_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.target_graph, stream=self.target_stream):
            self.static_target_output, self.static_target_probs = target_forward()

    @torch.inference_mode()
    def replay_target_graph(self, cache, verification_idx, verification_block):
        """ Replay the captured target CUDA graph """
        if self.target_graph is None:
            self.capture_target_graph(cache, verification_idx, verification_block) 
        self.static_verification_block.copy_(verification_block)
        self.static_verification_indices.copy_(torch.arange(BLOCK + 1, device=self.target_device)[None] + verification_idx)
        self.static_attn_mask.copy_(
            self.static_kv_indices[None, None, None, :]
            <= self.static_verification_indices[:, None, :, None]
        )
        for layer in cache.layers:
            layer.cumulative_length.fill_(verification_idx)
        self.target_graph.replay()
        return self.static_target_output, self.static_target_probs

    @torch.inference_mode()
    def update_context_kv(self, h_target, verification_idx):
        """ Update kv cache with new context hidden states """
        start = self.cached_context_len
        end = verification_idx
        if start == end:
            return
        with record_function("context_kv_update"):
            new_h = h_target[:, start:end, :]
            new_indices = self.static_context_indices[start:end].unsqueeze(0)
            new_kv = self.draft_model.project_context(new_h, new_indices)
            for (static_k, static_v), (new_k, new_v) in zip(self.static_context_kv, new_kv):
                static_k[:, :, start:end, :].copy_(new_k)
                static_v[:, :, start:end, :].copy_(new_v)
        self.cached_context_len = end

    @torch.inference_mode()
    def capture_draft_graph(self, cache, verification_idx, draft_spine, h_target):
        """ Capture draft graph """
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

        with torch.cuda.stream(self.draft_stream):
            for _ in range(3):
                self.draft_forward()

        self.draft_stream.synchronize()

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
        """ Replay draft graph """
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
    def capture_fallback_graph(self, h_backbone, unrefined_logits, cond_token):
        """ Capture fallback refinement graph """
        self.static_fallback_h_backbone = h_backbone.clone()
        self.static_fallback_unrefined_logits = unrefined_logits.clone()
        self.static_fallback_cond_token = cond_token.reshape(-1).clone()
        def fallback_forward():
            return self.refinement(self.static_fallback_h_backbone, self.static_fallback_unrefined_logits, self.static_fallback_cond_token)

        with torch.cuda.stream(self.verification_stream):
            for _ in range(3):
                fallback_forward()
        self.verification_stream.synchronize()

        self.fallback_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.fallback_graph, stream=self.verification_stream):
            self.static_fallback_tokens, self.static_fallback_probs = fallback_forward()

    @torch.inference_mode()
    def replay_fallback_graph(self, h_backbone, unrefined_logits, cond_token):
        """ Replay fallback refinement graph """
        if os.getenv("EAGER_DRAFT") == "1":
            return self.refinement(h_backbone, unrefined_logits, cond_token)
        if self.fallback_graph is None:
            self.capture_fallback_graph(h_backbone, unrefined_logits, cond_token)
        self.static_fallback_h_backbone.copy_(h_backbone)
        self.static_fallback_unrefined_logits.copy_(unrefined_logits)
        self.static_fallback_cond_token.copy_(cond_token.reshape(-1))
        self.fallback_graph.replay()
        return self.static_fallback_tokens, self.static_fallback_probs

    @torch.inference_mode()
    def forward(self, cache, verification_idx, verification_block, draft_probs, h_target):
        """ One round of DPara """

        verification_block_target_device = verification_block.to(self.target_device)
        verification_block_draft_device = verification_block.to(self.draft_device)
        draft_probs = draft_probs.to(self.draft_device)
        self.target_stream.wait_stream(torch.cuda.current_stream(self.target_device))
        self.draft_stream.wait_stream(torch.cuda.current_stream(self.draft_device))
        self.verification_stream.wait_stream(torch.cuda.current_stream(self.draft_device))

        with torch.cuda.stream(self.target_stream):
            with record_function("target_forward"):
                target_output, target_probs = self.replay_target_graph(cache, verification_idx, verification_block_target_device)

        with torch.cuda.stream(self.draft_stream):
            with record_function("parallel_draft_backbone"):
                h_backbone, unrefined_logits = self.replay_draft_graph(cache, verification_idx, verification_block_draft_device, h_target)

        with torch.cuda.stream(self.verification_stream):
            self.verification_stream.wait_stream(self.target_stream)
            target_probs = target_probs.to(self.draft_device)
            with record_function("verification"):
                accept_count, target_residual, all_accepted = self.verification(target_probs[:, :BLOCK, :], draft_probs, verification_block_draft_device[:, 1:])
            with record_function("bonus_or_replacement_sampling"):
                probs = target_probs[:, BLOCK, :] if all_accepted else target_residual
                bonus_or_replacement = torch.multinomial(probs, 1).squeeze(1)

        with torch.cuda.stream(self.target_stream):
            for layer in cache.layers:
                layer.cumulative_length.fill_(verification_idx + accept_count + 1)

        with torch.cuda.stream(self.verification_stream):
            h_new = extract_context_feature(target_output.hidden_states, LAYERS)[:, :accept_count + 1, :].to(self.draft_device)
            h_target = torch.cat([h_target, h_new], dim=1)

            self.verification_stream.wait_stream(self.draft_stream)
            branch = slice(accept_count, accept_count + 1)
            with record_function("critical_path_refinement"):
                new_draft_tokens, new_draft_probs = self.replay_fallback_graph(h_backbone[branch], unrefined_logits[branch], bonus_or_replacement)

            new_verification_block = torch.cat([bonus_or_replacement.reshape(1, 1), new_draft_tokens], dim=1)
            new_draft_probs = new_draft_probs.clone()

        torch.cuda.current_stream(self.draft_device).wait_stream(self.verification_stream)
        torch.cuda.current_stream(self.target_device).wait_stream(self.target_stream)

        return new_verification_block, new_draft_probs, h_target, accept_count, False
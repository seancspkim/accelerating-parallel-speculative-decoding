import argparse
import subprocess
import sys
import torch
import torch.nn.functional as F
from pathlib import Path
import model as model_module
from model import AcceleratedPSD, BLOCK


class AblatedPSD(AcceleratedPSD):

    disabled = None

    @torch.inference_mode()
    def replay_target_graph(self, cache, verification_idx, verification_block):
        if self.disabled != "target":
            return super().replay_target_graph(cache, verification_idx, verification_block)

        if self.target_graph is None:
            self.static_verification_block = verification_block.clone()
            self.static_verification_indices = torch.arange(BLOCK + 1, device=self.target_device)[None] + verification_idx
            self.static_kv_indices = torch.arange(cache.layers[0].keys.shape[-2], device=self.target_device)
            self.static_attn_mask = self.static_kv_indices[None, None, None, :] <= self.static_verification_indices[:, None, :, None]
            self.target_graph = True

        self.static_verification_block.copy_(verification_block)
        self.static_verification_indices.copy_(torch.arange(BLOCK + 1, device=self.target_device)[None] + verification_idx)
        self.static_attn_mask.copy_(self.static_kv_indices[None, None, None, :] <= self.static_verification_indices[:, None, :, None])

        for layer in cache.layers:
            layer.cumulative_length.fill_(verification_idx)

        output = self.target_model(input_ids=self.static_verification_block, position_ids=self.static_verification_indices, attention_mask={"full_attention": self.static_attn_mask}, past_key_values=cache, use_cache=True, output_hidden_states=True, get_h_target_live=self.get_h_target_live)
        return output, F.softmax(output.logits.float(), dim=-1)

    @torch.inference_mode()
    def replay_draft_graph(self, cache, verification_idx, draft_spine, h_target):
        if self.disabled != "backbone":
            return super().replay_draft_graph(cache, verification_idx, draft_spine, h_target)

        first = self.draft_graph is None

        if first:
            ctxlen = cache.layers[0].keys.shape[-2]
            self.static_context_kv = tuple((torch.zeros((1, layer.self_attn.num_key_value_heads, ctxlen, layer.self_attn.head_dim), device=self.draft_device, dtype=h_target.dtype), torch.zeros((1, layer.self_attn.num_key_value_heads, ctxlen, layer.self_attn.head_dim), device=self.draft_device, dtype=h_target.dtype)) for layer in self.draft_model.layers)
            self.cached_context_len = 0
            self.static_draft_spine = draft_spine.clone()
            self.static_verification_idx = torch.tensor(verification_idx, device=self.draft_device, dtype=torch.long)
            self.static_context_indices = torch.arange(ctxlen, device=self.draft_device)
            self.static_query_offsets = torch.tensor(self.get_queries(0), device=self.draft_device, dtype=torch.long)
            self.static_placeholders = torch.full((1, (BLOCK + 1) * BLOCK), self.draft_model.mask_token_id, device=self.draft_device, dtype=torch.long)
            self.draft_graph = True

        self.static_draft_spine.copy_(draft_spine)
        self.static_verification_idx.fill_(verification_idx)
        self.update_context_kv(h_target, verification_idx)

        q = torch.cat([self.static_draft_spine, self.static_placeholders], dim=1)
        q_embd = self.draft_model.embed_tokens(q)
        q_indices = (self.static_query_offsets + self.static_verification_idx).unsqueeze(0)
        h = self.draft_model._forward_backbone(position_ids=q_indices, attention_mask=self.get_attention_mask(), noise_embedding=q_embd, context_kv=self.static_context_kv)
        h = h[:, BLOCK + 1:]
        logits = self.draft_model.compute_logits(h)
        h = h.reshape(BLOCK + 1, BLOCK, -1)
        logits = logits.reshape(BLOCK + 1, BLOCK, -1)

        if first:
            self.static_draft_h = h
            self.static_draft_logits = logits
        else:
            self.static_draft_h.copy_(h)
            self.static_draft_logits.copy_(logits)

        return self.static_draft_h, self.static_draft_logits

    @torch.inference_mode()
    def replay_speculator_graph(self, h_backbone, unrefined_logits, h_target_live, draft_probs):
        if self.disabled != "speculator":
            return super().replay_speculator_graph(h_backbone, unrefined_logits, h_target_live, draft_probs)

        if self.speculator_graph is None:
            self.static_h_target_live = h_target_live.clone()
            self.static_speculator_draft_probs = draft_probs.clone()
            self.speculator_graph = True

        self.static_h_target_live.copy_(h_target_live)
        self.static_speculator_draft_probs.copy_(draft_probs)
        return self.speculative_refine(h_backbone, unrefined_logits, self.static_h_target_live, self.static_speculator_draft_probs)

    @torch.inference_mode()
    def replay_fallback_graph(self, h_backbone, unrefined_logits, cond_token):
        if self.disabled != "fallback":
            return super().replay_fallback_graph(h_backbone, unrefined_logits, cond_token)

        if self.fallback_graph is None:
            self.static_fallback_h_backbone = h_backbone.clone()
            self.static_fallback_unrefined_logits = unrefined_logits.clone()
            self.static_fallback_cond_token = cond_token.reshape(-1).clone()
            self.fallback_graph = True

        self.static_fallback_h_backbone.copy_(h_backbone)
        self.static_fallback_unrefined_logits.copy_(unrefined_logits)
        self.static_fallback_cond_token.copy_(cond_token.reshape(-1))

        return self.refinement(self.static_fallback_h_backbone, self.static_fallback_unrefined_logits, self.static_fallback_cond_token)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--disable", choices=["target", "backbone", "speculator", "fallback"])
    parser.add_argument("--draft_name_or_path")
    parser.add_argument("--speculator")
    parser.add_argument("--outdir", default="profiles/ablation")
    args = parser.parse_args()

    if args.disable is None:
        for mode in ("target", "backbone", "speculator", "fallback"):
            out = Path(args.outdir) / mode
            out.mkdir(parents=True, exist_ok=True)

            cmd = [sys.executable, "-u", __file__, "--disable", mode, "--outdir", str(out)]
            if args.draft_name_or_path:
                cmd.extend(["--draft_name_or_path", args.draft_name_or_path])
            if args.speculator:
                cmd.extend(["--speculator", args.speculator])

            print(f"\n===== WITHOUT {mode.upper()} GRAPH =====", flush=True)

            with open(out / "profile.log", "w") as log:
                process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                if process.wait() != 0:
                    raise RuntimeError(f"Ablation failed: {mode}")
        return

    AblatedPSD.disabled = args.disable
    model_module.AcceleratedPSD = AblatedPSD

    import profiling

    if args.draft_name_or_path:
        profiling.DRAFT_ID = args.draft_name_or_path
    if args.speculator:
        profiling.SPECULATOR_PATH = args.speculator

    sys.argv = ["profiling.py", "--benchmark", "--outdir", args.outdir]
    profiling.benchmark_profile()


if __name__ == "__main__":
    main()

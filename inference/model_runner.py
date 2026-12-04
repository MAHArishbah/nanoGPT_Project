"""
Runs a trained GPT (model.py, any variant: GPT-2 / LLaMA-style blocks, dense or MoE) on a packed
batch with a paged KV cache.

It reuses the model's own modules and weights (wte, wpe, ln_1, c_attn, c_proj, ln_2, mlp, ln_f,
lm_head) and only replaces the parts that assume one (B, T) batch with a single shared position:
positions are given per token (RoPE / learned positions), and attention reads K/V through block
tables. model.py itself is not changed.
"""

from dataclasses import dataclass

import torch

from inference.attention import AttnMetadata, paged_attention, write_kv
from model import apply_rope


@dataclass
class BatchItem:
    """The tokens one sequence feeds through the model this step."""

    token_ids: list[int]  # the new tokens
    start_pos: int  # absolute position of token_ids[0] (= tokens already in the cache)
    block_table: list[int]


class ModelRunner:
    def __init__(self, model, num_blocks: int, block_size: int):
        self.model = model.eval()
        cfg = model.config
        self.n_layer, self.n_head, self.n_embd = cfg.n_layer, cfg.n_head, cfg.n_embd
        self.head_size = cfg.n_embd // cfg.n_head
        self.block_size = block_size
        param = next(model.parameters())
        self.device, self.dtype = param.device, param.dtype
        shape = (self.n_layer, num_blocks, block_size, self.n_head, self.head_size)
        self.k_cache = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.v_cache = torch.zeros(shape, dtype=self.dtype, device=self.device)

    def kv_cache_bytes(self) -> int:
        return 2 * self.k_cache.numel() * self.k_cache.element_size()

    def _prepare(self, items: list[BatchItem]):
        """Flatten the items into packed tensors and the attention metadata."""
        bs = self.block_size
        ids, pos, slots, seq_idx, tok_idx = [], [], [], [], []
        ctx_lens, query_lens = [], []
        for b, it in enumerate(items):
            n = len(it.token_ids)
            ids += it.token_ids
            for t in range(n):
                p = it.start_pos + t
                pos.append(p)
                slots.append(it.block_table[p // bs] * bs + p % bs)
            seq_idx += [b] * n
            tok_idx += range(n)
            ctx_lens.append(it.start_pos + n)
            query_lens.append(n)
        max_blocks = max(len(it.block_table) for it in items)
        tables = [it.block_table + [0] * (max_blocks - len(it.block_table)) for it in items]

        def t(x):
            return torch.tensor(x, dtype=torch.long, device=self.device)

        meta = AttnMetadata(
            slot_mapping=t(slots), block_tables=t(tables), ctx_lens=t(ctx_lens), query_lens=t(query_lens),
            seq_idx=t(seq_idx), tok_idx=t(tok_idx), max_query_len=max(query_lens), max_ctx_len=max(ctx_lens),
        )
        return t(ids), t(pos), meta

    @torch.inference_mode()
    def forward(self, items: list[BatchItem], logits_indices: list[int]) -> torch.Tensor:
        """Run the packed batch, writing every new token's K/V into the cache. Returns float32 logits
        (len(logits_indices), vocab) at the given packed positions (e.g. each sequence's last token)."""
        m = self.model
        cfg = m.config
        input_ids, positions, meta = self._prepare(items)
        T, nh, hs = input_ids.numel(), self.n_head, self.head_size

        x = m.transformer.wte(input_ids)  # (T, C)
        rope = None
        if cfg.pos_emb == "learned":
            x = x + m.transformer.wpe(positions)
        else:  # RoPE: each token rotated by its own position
            rope = (m.rope_cos[positions].unsqueeze(1), m.rope_sin[positions].unsqueeze(1))  # (T, 1, hs)

        for layer, block in enumerate(m.transformer.h):
            attn = block.attn
            q, k, v = attn.c_attn(block.ln_1(x)).split(self.n_embd, dim=-1)
            q, k, v = q.view(T, nh, hs), k.view(T, nh, hs), v.view(T, nh, hs)
            if rope is not None:
                q, k = apply_rope(q, *rope), apply_rope(k, *rope)
            write_kv(self.k_cache[layer], self.v_cache[layer], k, v, meta.slot_mapping)
            y = paged_attention(q, self.k_cache[layer], self.v_cache[layer], meta)
            x = x + attn.c_proj(y.reshape(T, self.n_embd))

            h = block.ln_2(x).unsqueeze(0)  # the MLPs take (B, T, C); every token is independent
            if getattr(block, "is_moe", False):
                h, _ = block.mlp(h)  # eval mode: dropless routing, so batching never changes a token's output
            else:
                h = block.mlp(h)
            x = x + h[0]

        idx = torch.tensor(logits_indices, dtype=torch.long, device=self.device)
        return m.lm_head(m.transformer.ln_f(x[idx])).float()

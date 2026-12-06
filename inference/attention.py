"""
Attention over a paged KV cache, for a packed batch of sequences.

Packed batch: the new tokens of all scheduled sequences are concatenated into one (T, ...) tensor
(no padding). Sequence b contributes query_lens[b] tokens, which are the *last* query_lens[b]
tokens of its context of ctx_lens[b] tokens (the earlier ones are already in the cache). This one
layout covers a whole-prompt prefill, a prefill chunk, a single decode token and a speculative
verify window alike.

This is the reference implementation: it gathers every sequence's blocks into a padded
contiguous K/V tensor and calls scaled_dot_product_attention with an explicit causal mask.
Simple and exact; fast kernels (FlexAttention, flash-attn's paged kernel) can replace it later
behind the same signature.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class AttnMetadata:
    """Shapes and indices that describe one packed batch, shared by every layer."""

    slot_mapping: torch.Tensor  # (T,) cache slot (block_id * block_size + offset) each new token's K/V goes to
    block_tables: torch.Tensor  # (B, max_blocks) physical block ids per sequence, padded with 0
    ctx_lens: torch.Tensor  # (B,) tokens of context per sequence after this step (cached + new)
    query_lens: torch.Tensor  # (B,) new tokens per sequence in this batch
    seq_idx: torch.Tensor  # (T,) which sequence each packed token belongs to
    tok_idx: torch.Tensor  # (T,) its index among that sequence's new tokens
    max_query_len: int
    max_ctx_len: int


def write_kv(k_cache: torch.Tensor, v_cache: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
             slot_mapping: torch.Tensor) -> None:
    """Store the new tokens' k, v (T, nh, hs) at their slots of one layer's cache (num_blocks, bs, nh, hs)."""
    nh, hs = k.shape[1], k.shape[2]
    k_cache.view(-1, nh, hs).index_copy_(0, slot_mapping, k)
    v_cache.view(-1, nh, hs).index_copy_(0, slot_mapping, v)


def paged_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                    meta: AttnMetadata) -> torch.Tensor:
    """Causal attention of the packed queries q (T, nh, hs) over each sequence's cached K/V.
    The new tokens' K/V must already be written (write_kv). Returns (T, nh, hs)."""
    B = meta.ctx_lens.numel()
    block_size = k_cache.shape[1]
    nh, hs = q.shape[1], q.shape[2]
    Tq, C = meta.max_query_len, meta.max_ctx_len
    nb = -(-C // block_size)

    # gather each sequence's blocks into a contiguous (B, nh, C, hs) tensor
    tables = meta.block_tables[:, :nb]
    k = k_cache[tables].reshape(B, nb * block_size, nh, hs)[:, :C].transpose(1, 2)
    v = v_cache[tables].reshape(B, nb * block_size, nh, hs)[:, :C].transpose(1, 2)

    # scatter the packed queries into a padded (B, nh, Tq, hs) tensor
    q_pad = q.new_zeros(B, Tq, nh, hs)
    q_pad[meta.seq_idx, meta.tok_idx] = q
    q_pad = q_pad.transpose(1, 2)

    # query t of sequence b sits at absolute position ctx_len - query_len + t and may see keys 0..that
    # position. Padding query rows still see key 0, so no row is fully masked (which would give NaN)
    q_pos = (meta.ctx_lens - meta.query_lens)[:, None] + torch.arange(Tq, device=q.device)[None]  # (B, Tq)
    k_pos = torch.arange(C, device=q.device)
    mask = (k_pos[None, None, :] <= q_pos[:, :, None]) & (k_pos[None, None, :] < meta.ctx_lens[:, None, None])

    out = F.scaled_dot_product_attention(q_pad, k, v, attn_mask=mask[:, None])  # (B, nh, Tq, hs)
    return out.transpose(1, 2)[meta.seq_idx, meta.tok_idx]  # back to packed (T, nh, hs)

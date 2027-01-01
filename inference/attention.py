"""
Attention over a paged KV cache, for a packed batch of sequences (CPU + CUDA portable).

Packed batch: the new tokens of all scheduled sequences are concatenated into one (T, ...) tensor
(no padding). Sequence b contributes query_lens[b] tokens, which are the *last* query_lens[b]
tokens of its context of ctx_lens[b] tokens (the earlier ones are already in the cache).

Optimisations over the naive padded gather:
  - CPU & mixed prefill: unpadded per-sequence dispatch with zero-copy contiguous-run views and
    mask-free SDPA fast paths (`is_causal=False` decode, `is_causal=True` full prefill).
  - Fragmented / long-context runs: zero-copy run-coalesced online Flash-Paged Attention in fp32.
  - CUDA batched decode (`max_query_len == 1`, `B > 1`): single 2D-grid `(B, nh)` `@triton.jit`
    paged-decode launch (with runtime block count — compiles once for all lengths and reads
    precomputed `meta.block_tables` directly with zero per-layer GPU allocations), or a single
    batched `F.scaled_dot_product_attention` call when Triton is unavailable or sequences span
    multiple slabs — avoiding `B` serial kernel launches per layer on GPU.
"""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

# Optional Triton fused CUDA batched paged-decode kernel (2D grid: batch x heads; runtime block count)
_HAS_TRITON = False
_triton_batched_paged_decode_kernel = None
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_batched_paged_decode_kernel(
        Q_ptr, K_slab_ptr, V_slab_ptr, Out_ptr,
        Block_tables_ptr, Ctx_lens_ptr,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kt, stride_kh, stride_kd,
        stride_ob, stride_oh, stride_od,
        stride_bt_b, stride_bt_n,
        slab_base_block, scale,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        seq_id = tl.program_id(0)
        head_id = tl.program_id(1)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_t = tl.arange(0, BLOCK_SIZE)

        clen = tl.load(Ctx_lens_ptr + seq_id)
        num_blocks = (clen + BLOCK_SIZE - 1) // BLOCK_SIZE

        q = tl.load(Q_ptr + seq_id * stride_qb + head_id * stride_qh + offs_d * stride_qd).to(tl.float32)
        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for bi in range(num_blocks):
            phys_blk = tl.load(Block_tables_ptr + seq_id * stride_bt_b + bi * stride_bt_n)
            blk_off = phys_blk - slab_base_block
            tok_pos = bi * BLOCK_SIZE + offs_t
            valid = tok_pos < clen
            k_ptrs = (
                K_slab_ptr + blk_off * stride_kb + offs_t[:, None] * stride_kt
                + head_id * stride_kh + offs_d[None, :] * stride_kd
            )
            v_ptrs = (
                V_slab_ptr + blk_off * stride_kb + offs_t[:, None] * stride_kt
                + head_id * stride_kh + offs_d[None, :] * stride_kd
            )
            k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
            v = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)

            scores = tl.sum(k * q[None, :], axis=1) * scale
            scores = tl.where(valid, scores, float("-inf"))
            m_blk = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            p = tl.where(valid, p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        out = acc / l_i
        tl.store(Out_ptr + seq_id * stride_ob + head_id * stride_oh + offs_d * stride_od, out.to(Out_ptr.dtype.element_ty))

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False
    _triton_batched_paged_decode_kernel = None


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


def _sdpa_single(q_b: torch.Tensor, k_b: torch.Tensor, v_b: torch.Tensor, qlen: int, clen: int,
                 chunk_masks: dict) -> torch.Tensor:
    if qlen == 1:
        return F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=False)
    if qlen == clen:
        return F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True)
    key = (qlen, clen)
    mask = chunk_masks.get(key)
    if mask is None:
        start = clen - qlen
        q_pos = torch.arange(start, clen, device=q_b.device)[:, None]
        k_pos = torch.arange(clen, device=q_b.device)[None, :]
        mask = (k_pos <= q_pos)[None, None]
        chunk_masks[key] = mask
    return F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=mask)


def paged_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                    meta: AttnMetadata) -> torch.Tensor:
    """Unpadded per-sequence causal attention over a flat (num_blocks, bs, nh, hs) KV cache."""
    bs = k_cache.shape[1]
    nh, hs = q.shape[1], q.shape[2]
    q_lens = getattr(meta, "_q_lens_py", None)
    if q_lens is None:
        q_lens = meta.query_lens.tolist()
        c_lens = meta.ctx_lens.tolist()
        blks_list = [meta.block_tables[b, :(cl + bs - 1) // bs].tolist() for b, cl in enumerate(c_lens)]
        chunk_masks = {}
    else:
        c_lens = meta._c_lens_py
        blks_list = meta._blks_py
        chunk_masks = meta._chunk_masks

    out = torch.empty_like(q)
    off = 0
    for b, (qlen, clen, blks_py) in enumerate(zip(q_lens, c_lens, blks_list)):
        nb_b = len(blks_py)
        q_b = q[off:off + qlen].transpose(0, 1).unsqueeze(0)
        b0 = blks_py[0]
        if all(blk == b0 + i for i, blk in enumerate(blks_py)):
            k_b = k_cache[b0:b0 + nb_b].reshape(nb_b * bs, nh, hs)[:clen].transpose(0, 1).unsqueeze(0)
            v_b = v_cache[b0:b0 + nb_b].reshape(nb_b * bs, nh, hs)[:clen].transpose(0, 1).unsqueeze(0)
        else:
            tbl_b = meta.block_tables[b, :nb_b]
            k_b = k_cache.index_select(0, tbl_b).reshape(nb_b * bs, nh, hs)[:clen].transpose(0, 1).unsqueeze(0)
            v_b = v_cache.index_select(0, tbl_b).reshape(nb_b * bs, nh, hs)[:clen].transpose(0, 1).unsqueeze(0)
        o_b = _sdpa_single(q_b, k_b, v_b, qlen, clen, chunk_masks)
        out[off:off + qlen].copy_(o_b[0].transpose(0, 1))
        del k_b, v_b, o_b
        off += qlen
    return out


# ---------------------------------------------------------------- slab-backed zero-copy attention


def coalesce_slab_runs(blks_py: list[int], slab_blocks: int, block_size: int, clen: int):
    """Group physical block IDs into maximal contiguous same-slab runs:
    [(sid, off0, run_blocks, start_tok, valid_toks), ...]."""
    runs = []
    n = len(blks_py)
    i = 0
    while i < n:
        b0 = blks_py[i]
        sid = b0 // slab_blocks
        off0 = b0 % slab_blocks
        j = i + 1
        while j < n and blks_py[j] == b0 + (j - i) and (blks_py[j] // slab_blocks) == sid:
            j += 1
        run_blocks = j - i
        start_tok = i * block_size
        valid_toks = min(run_blocks * block_size, clen - start_tok)
        runs.append((sid, off0, run_blocks, start_tok, valid_toks))
        i = j
    return runs


def _online_decode_runs(q_vec: torch.Tensor, kv_pool, layer: int, runs, scale: float) -> torch.Tensor:
    """Zero-copy online FlashDecoding over contiguous same-slab runs for qlen == 1."""
    nh, hs = q_vec.shape
    bs = kv_pool.block_size
    qf = q_vec.float()
    m = torch.full((nh,), float("-inf"), dtype=torch.float32, device=q_vec.device)
    l = torch.zeros((nh,), dtype=torch.float32, device=q_vec.device)
    acc = torch.zeros((nh, hs), dtype=torch.float32, device=q_vec.device)

    for sid, off0, run_blocks, _start_tok, valid_toks in runs:
        slab = kv_pool.ensure_slab(sid)
        k_r = slab[0, layer, off0:off0 + run_blocks].reshape(run_blocks * bs, nh, hs)[:valid_toks]
        v_r = slab[1, layer, off0:off0 + run_blocks].reshape(run_blocks * bs, nh, hs)[:valid_toks]
        scores = torch.einsum("hd,thd->ht", qf, k_r.float()) * scale
        m_blk = scores.max(dim=-1).values
        m_new = torch.maximum(m, m_blk)
        alpha = torch.exp(m - m_new)
        p = torch.exp(scores - m_new[:, None])
        l = l * alpha + p.sum(dim=-1)
        acc = acc * alpha[:, None] + torch.einsum("ht,thd->hd", p, v_r.float())
        m = m_new
        del scores, p

    return (acc / l[:, None]).to(q_vec.dtype).unsqueeze(0)


def _online_prefill_runs(q_seq: torch.Tensor, kv_pool, layer: int, runs, qlen: int, clen: int,
                         scale: float) -> torch.Tensor:
    """Zero-copy online FlashAttention over contiguous same-slab runs for qlen > 1."""
    nh, hs = q_seq.shape[1], q_seq.shape[2]
    bs = kv_pool.block_size
    start_q = clen - qlen
    q_pos = torch.arange(start_q, clen, device=q_seq.device)[:, None]
    qf = q_seq.transpose(0, 1).float()

    m = torch.full((nh, qlen), float("-inf"), dtype=torch.float32, device=q_seq.device)
    l = torch.zeros((nh, qlen), dtype=torch.float32, device=q_seq.device)
    acc = torch.zeros((nh, qlen, hs), dtype=torch.float32, device=q_seq.device)

    for sid, off0, run_blocks, start_tok, valid_toks in runs:
        if start_tok >= clen:
            break
        slab = kv_pool.ensure_slab(sid)
        k_r = slab[0, layer, off0:off0 + run_blocks].reshape(run_blocks * bs, nh, hs)[:valid_toks]
        v_r = slab[1, layer, off0:off0 + run_blocks].reshape(run_blocks * bs, nh, hs)[:valid_toks]
        scores = torch.matmul(qf, k_r.permute(1, 2, 0).float()) * scale
        if start_tok + valid_toks > start_q:
            k_pos = torch.arange(start_tok, start_tok + valid_toks, device=q_seq.device)[None, :]
            scores.masked_fill_((k_pos > q_pos)[None], float("-inf"))
        m_blk = scores.max(dim=-1).values
        m_new = torch.maximum(m, m_blk)
        safe_m = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
        alpha = torch.where(torch.isfinite(m), torch.exp(m - safe_m), torch.zeros_like(m))
        p = torch.exp(scores - safe_m[:, :, None])
        l = l * alpha + p.sum(dim=-1)
        acc = acc * alpha[:, :, None] + torch.matmul(p, v_r.transpose(0, 1).float())
        m = m_new
        del scores, p

    return (acc / l[:, :, None]).transpose(0, 1).to(q_seq.dtype)


def _cuda_batched_decode_attention(q: torch.Tensor, kv_pool, layer: int, meta: AttnMetadata,
                                   runs_cache) -> torch.Tensor:
    """Single-launch batched decode attention on CUDA (`max_query_len == 1`, `B > 1`):
      1. If Triton is available and all sequences live in one slab (power-of-2 head_dim & block_size):
         launches one 2D-grid `(B, nh)` fused Triton kernel with runtime block counts (0 gather bytes,
         0 per-layer GPU allocations, compiles once for all lengths).
      2. Otherwise: one batched SDPA launch over gathered `(B, nh, max_ctx, hs)` K/V tensors."""
    B, nh, hs = q.shape
    bs = kv_pool.block_size
    scale = 1.0 / math.sqrt(hs)

    # Fast path: single-slab fused 2D-grid Triton launch (no gather copy, no per-layer alloc)
    all_sids = {r[0] for runs in runs_cache for r in runs}
    if (_HAS_TRITON and _triton_batched_paged_decode_kernel is not None
            and len(all_sids) == 1 and (hs & (hs - 1) == 0) and (bs & (bs - 1) == 0)):
        sid = next(iter(all_sids))
        slab = kv_pool.ensure_slab(sid)
        k_l, v_l = slab[0, layer], slab[1, layer]
        out = torch.empty_like(q)
        _triton_batched_paged_decode_kernel[(B, nh)](
            q, k_l, v_l, out,
            meta.block_tables, meta.ctx_lens,
            q.stride(0), q.stride(1), q.stride(2),
            k_l.stride(0), k_l.stride(1), k_l.stride(2), k_l.stride(3),
            out.stride(0), out.stride(1), out.stride(2),
            meta.block_tables.stride(0), meta.block_tables.stride(1),
            sid * kv_pool.slab_blocks, scale,
            BLOCK_SIZE=bs, HEAD_DIM=hs,
        )
        return out

    # Batched SDPA fallback on CUDA (1 SDPA kernel launch instead of B serial launches)
    C = meta.max_ctx_len
    k_batch = torch.zeros((B, nh, C, hs), dtype=q.dtype, device=q.device)
    v_batch = torch.zeros((B, nh, C, hs), dtype=q.dtype, device=q.device)
    for b, (clen, blks_py) in enumerate(zip(meta._c_lens_py, meta._blks_py)):
        k_b, v_b = kv_pool.gather_seq_kv(layer, blks_py, clen)
        k_batch[b, :, :clen].copy_(k_b[0])
        v_batch[b, :, :clen].copy_(v_b[0])
    decode_mask = getattr(meta, "_cuda_decode_mask", None)
    if decode_mask is None:
        k_pos = torch.arange(C, device=q.device)
        decode_mask = (k_pos[None, :] < meta.ctx_lens[:, None])[:, None, None, :]  # (B, 1, 1, C)
        meta._cuda_decode_mask = decode_mask
    q_batched = q.unsqueeze(2)  # (B, nh, 1, hs)
    out = F.scaled_dot_product_attention(q_batched, k_batch, v_batch, attn_mask=decode_mask)
    return out[:, :, 0, :]


def slab_paged_attention(q: torch.Tensor, kv_pool, layer: int, meta: AttnMetadata) -> torch.Tensor:
    """Hybrid zero-copy paged attention over a SlabKVPool (CPU + CUDA + 2D Triton batched decode)."""
    q_lens = meta._q_lens_py
    c_lens = meta._c_lens_py
    blks_list = meta._blks_py
    chunk_masks = meta._chunk_masks
    runs_cache = getattr(meta, "_slab_runs_py", None)
    if runs_cache is None:
        runs_cache = [
            coalesce_slab_runs(blks, kv_pool.slab_blocks, kv_pool.block_size, clen)
            for blks, clen in zip(blks_list, c_lens)
        ]
        meta._slab_runs_py = runs_cache

    # On CUDA, batch pure-decode steps into a single Triton or SDPA launch instead of B serial calls
    if q.is_cuda and len(q_lens) > 1 and meta.max_query_len == 1:
        return _cuda_batched_decode_attention(q, kv_pool, layer, meta, runs_cache)

    nh, hs = q.shape[1], q.shape[2]
    bs = kv_pool.block_size
    scale = 1.0 / math.sqrt(hs)
    out = torch.empty_like(q)
    off = 0

    for qlen, clen, blks_py, runs in zip(q_lens, c_lens, blks_list, runs_cache):
        n_runs = len(runs)
        if n_runs == 1:
            sid, off0, run_blocks, _st, valid_toks = runs[0]
            slab = kv_pool.ensure_slab(sid)
            q_b = q[off:off + qlen].transpose(0, 1).unsqueeze(0)
            k_b = slab[0, layer, off0:off0 + run_blocks].reshape(run_blocks * bs, nh, hs)[:valid_toks].transpose(0, 1).unsqueeze(0)
            v_b = slab[1, layer, off0:off0 + run_blocks].reshape(run_blocks * bs, nh, hs)[:valid_toks].transpose(0, 1).unsqueeze(0)
            o_b = _sdpa_single(q_b, k_b, v_b, qlen, clen, chunk_masks)
            out[off:off + qlen].copy_(o_b[0].transpose(0, 1))
            del k_b, v_b, o_b
        elif qlen == 1 and (n_runs <= 4 or clen > 1024 or q.is_cuda):
            out[off:off + 1].copy_(_online_decode_runs(q[off], kv_pool, layer, runs, scale))
        elif n_runs <= 4 or clen > 1024:
            out[off:off + qlen].copy_(_online_prefill_runs(q[off:off + qlen], kv_pool, layer, runs, qlen, clen, scale))
        else:
            q_b = q[off:off + qlen].transpose(0, 1).unsqueeze(0)
            k_b, v_b = kv_pool.gather_seq_kv(layer, blks_py, clen)
            o_b = _sdpa_single(q_b, k_b, v_b, qlen, clen, chunk_masks)
            out[off:off + qlen].copy_(o_b[0].transpose(0, 1))
            del k_b, v_b, o_b
        off += qlen
    return out

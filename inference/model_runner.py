"""
Runs a trained GPT (model.py, any variant: GPT-2 / LLaMA-style blocks, dense or MoE, looped or
plain) on a packed batch with a dynamic slab-allocated paged KV cache (CPU + CUDA portable).

Memory optimisations (all lossless, model.py untouched):
  - Dynamic SlabKVPool: allocates KV memory on demand in fixed-size slabs (default 32 blocks) and
    returns empty slabs immediately (anonymous mmap + page-aligned MADV_DONTNEED + unmap on Linux
    CPU; on-demand tensors + torch.cuda.empty_cache() on CUDA).
  - Precomputed zero-sync slab write plans in _prepare(): zero GPU-CPU syncs and zero per-layer
    torch.unique calls across all layers.
  - Token-chunked (TOKEN_CHUNK=256) in-place SwiGLU/GELU, chunked c_attn/RoPE, and in-place
    residual additions: cuts peak transient activations >5x while improving L3/SRAM locality.
  - Sub-layer WeightStreamer (Linux CPU clean file-backed mmap checkpoints, verified strictly via
    /proc/self/smaps Private_Dirty==0 so anonymous/in-memory models are never zeroed) + vocab-chunked
    lm_head (VOCAB_CHUNK=4096).
"""

from dataclasses import dataclass
import ctypes
import mmap
import os
import sys

import torch
import torch.nn.functional as F

from inference.attention import AttnMetadata, slab_paged_attention

_IS_LINUX = sys.platform.startswith("linux")
_MADV_DONTNEED = 4
_PAGE = getattr(mmap, "PAGESIZE", 4096)
TOKEN_CHUNK = int(os.environ.get("NANOGPT_TOKEN_CHUNK", "256"))
VOCAB_CHUNK = int(os.environ.get("NANOGPT_VOCAB_CHUNK", "4096"))


@dataclass
class BatchItem:
    """The tokens one sequence feeds through the model this step."""

    token_ids: list[int]  # the new tokens
    start_pos: int  # absolute position of token_ids[0] (= tokens already in the cache)
    block_table: list[int]


# ---------------------------------------------------------------- dynamic slab KV pool


class _KVViewProxy:
    """Zero-byte shape/dtype/device descriptor exposed as runner.k_cache / runner.v_cache for
    backward compatibility with callers inspecting cache shape or element size."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, esize: int):
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self._esize = esize

    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def element_size(self) -> int:
        return self._esize


class SlabKVPool:
    """Dynamic slab-backed KV cache supporting Linux CPU (lazy anonymous mmap + MADV_DONTNEED +
    unmap) and CUDA / non-Linux (on-demand tensors + empty-slab reclamation)."""

    def __init__(
        self,
        num_kv_layers: int,
        num_blocks: int,
        block_size: int,
        n_head: int,
        head_size: int,
        dtype: torch.dtype,
        device: torch.device,
        slab_blocks: int = 32,
    ):
        self.num_kv_layers = num_kv_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.n_head = n_head
        self.head_size = head_size
        self.dtype = dtype
        self.device = device
        self.slab_blocks = max(1, min(slab_blocks, num_blocks))
        self.num_slabs = (num_blocks + self.slab_blocks - 1) // self.slab_blocks
        self.esize = torch.empty((), dtype=dtype).element_size()
        self._use_linux_mmap = _IS_LINUX and device.type == "cpu"

        self.slabs: list[torch.Tensor | None] = [None] * self.num_slabs
        self._mmaps: list = [None] * self.num_slabs
        self._slab_resident = [0] * self.num_slabs
        self._block_live = [False] * num_blocks
        self.slabs_allocated_total = 0
        self.slabs_freed_total = 0
        self._cuda_slabs_freed_since_empty = False

    def capacity_bytes(self) -> int:
        return 2 * self.num_kv_layers * self.num_blocks * self.block_size * self.n_head * self.head_size * self.esize

    def active_slab_bytes(self) -> int:
        return sum(s.numel() * self.esize for s in self.slabs if s is not None)

    def _slab_len(self, sid: int) -> int:
        start = sid * self.slab_blocks
        return min(self.slab_blocks, self.num_blocks - start)

    def ensure_slab(self, sid: int) -> torch.Tensor:
        slab = self.slabs[sid]
        if slab is not None:
            return slab
        sb = self._slab_len(sid)
        shape = (2, self.num_kv_layers, sb, self.block_size, self.n_head, self.head_size)
        if self._use_linux_mmap:
            nbytes = 2 * self.num_kv_layers * sb * self.block_size * self.n_head * self.head_size * self.esize
            mm = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            slab = torch.frombuffer(mm, dtype=self.dtype).view(*shape)
            self._mmaps[sid] = mm
        else:
            slab = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.slabs[sid] = slab
        self.slabs_allocated_total += 1
        return slab

    def mark_touched(self, block: int) -> None:
        if not self._block_live[block]:
            self._block_live[block] = True
            self._slab_resident[block // self.slab_blocks] += 1

    def release_block(self, block: int) -> None:
        sid = block // self.slab_blocks
        off = block % self.slab_blocks
        if self._block_live[block]:
            self._block_live[block] = False
            self._slab_resident[sid] -= 1
        slab = self.slabs[sid]
        if slab is None:
            return
        if self._slab_resident[sid] <= 0:
            self._slab_resident[sid] = 0
            # Drop our references without calling mm.close() explicitly: any still-live tensor
            # view holds a buffer reference to the mmap, so the mapping is unmapped safely as
            # soon as the last view is garbage-collected (never use-after-close).
            self.slabs[sid] = None
            self._mmaps[sid] = None
            del slab
            if self.device.type == "cuda":
                self._cuda_slabs_freed_since_empty = True
            self.slabs_freed_total += 1
            return
        mm = self._mmaps[sid]
        if mm is not None:
            L = self.num_kv_layers
            SB = self._slab_len(sid)
            blk_bytes = self.block_size * self.n_head * self.head_size * self.esize
            if blk_bytes >= _PAGE:
                for kv in range(2):
                    for layer in range(L):
                        raw_start = ((kv * L + layer) * SB + off) * blk_bytes
                        start = (raw_start + _PAGE - 1) & ~(_PAGE - 1)
                        end = (raw_start + blk_bytes) & ~(_PAGE - 1)
                        if end > start:
                            mm.madvise(mmap.MADV_DONTNEED, start, end - start)

    def maybe_empty_cuda_cache(self) -> None:
        """Return freed CUDA slab memory to the driver once when idle (avoids per-release sync churn)."""
        if self._cuda_slabs_freed_since_empty and self.device.type == "cuda":
            self._cuda_slabs_freed_since_empty = False
            torch.cuda.empty_cache()

    def write_kv_planned(self, layer: int, k: torch.Tensor, v: torch.Tensor, plan, mark_touched: bool) -> None:
        """Write k, v (n_c, nh, hs) using precomputed per-chunk slab write plan (zero GPU-CPU syncs)."""
        nh, hs = self.n_head, self.head_size
        touched_blks, entries = plan
        if mark_touched:
            for b in touched_blks:
                self.mark_touched(b)
        if len(entries) == 1 and entries[0][2] is None:
            sid, local_slots, _ = entries[0]
            slab = self.ensure_slab(sid)
            slab[0, layer].view(-1, nh, hs).index_copy_(0, local_slots, k)
            slab[1, layer].view(-1, nh, hs).index_copy_(0, local_slots, v)
            return
        for sid, local_slots, cidxs in entries:
            slab = self.ensure_slab(sid)
            slab[0, layer].view(-1, nh, hs).index_copy_(0, local_slots, k.index_select(0, cidxs))
            slab[1, layer].view(-1, nh, hs).index_copy_(0, local_slots, v.index_select(0, cidxs))

    def gather_seq_kv(self, layer: int, blks_py: list[int], clen: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather a single sequence's blocks across slabs into (1, nh, clen, hs) tensors."""
        bs, nh, hs, sb = self.block_size, self.n_head, self.head_size, self.slab_blocks
        nb = len(blks_py)
        b0 = blks_py[0]
        sid0 = b0 // sb
        if all(b == b0 + i and (b // sb) == sid0 for i, b in enumerate(blks_py)):
            slab = self.ensure_slab(sid0)
            off0 = b0 % sb
            k_b = slab[0, layer, off0:off0 + nb].reshape(nb * bs, nh, hs)[:clen].transpose(0, 1).unsqueeze(0)
            v_b = slab[1, layer, off0:off0 + nb].reshape(nb * bs, nh, hs)[:clen].transpose(0, 1).unsqueeze(0)
            return k_b, v_b
        if all((b // sb) == sid0 for b in blks_py):
            slab = self.ensure_slab(sid0)
            idx = torch.tensor([b % sb for b in blks_py], dtype=torch.long, device=self.device)
            k_b = slab[0, layer].index_select(0, idx).reshape(nb * bs, nh, hs)[:clen].transpose(0, 1).unsqueeze(0)
            v_b = slab[1, layer].index_select(0, idx).reshape(nb * bs, nh, hs)[:clen].transpose(0, 1).unsqueeze(0)
            return k_b, v_b
        k_buf = torch.empty((nb, bs, nh, hs), dtype=self.dtype, device=self.device)
        v_buf = torch.empty((nb, bs, nh, hs), dtype=self.dtype, device=self.device)
        for i, b in enumerate(blks_py):
            slab = self.ensure_slab(b // sb)
            off = b % sb
            k_buf[i].copy_(slab[0, layer, off])
            v_buf[i].copy_(slab[1, layer, off])
        k_b = k_buf.reshape(nb * bs, nh, hs)[:clen].transpose(0, 1).unsqueeze(0)
        v_b = v_buf.reshape(nb * bs, nh, hs)[:clen].transpose(0, 1).unsqueeze(0)
        return k_b, v_b


# ---------------------------------------------------------------- sub-layer weight streaming


def _get_madvise():
    if not _IS_LINUX:
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
        return libc.madvise
    except OSError:
        return None


def _page_aligned_range(ptr: int, nbytes: int):
    start = (ptr + _PAGE - 1) & ~(_PAGE - 1)
    end = (ptr + nbytes) & ~(_PAGE - 1)
    return (start, end - start) if end > start else None


def _clean_file_vmas() -> list[tuple[int, int]]:
    """Sorted (start, end) ranges of CLEAN file-backed VMAs from /proc/self/smaps.
    Strictly excludes anonymous/heap and Private_Dirty VMAs so MADV_DONTNEED can NEVER zero weights."""
    if not _IS_LINUX:
        return []
    clean = []
    cur = None
    try:
        with open("/proc/self/smaps") as f:
            for line in f:
                if "-" in line and len(line.split()) >= 5 and ":" not in line[:20]:
                    parts = line.split(None, 5)
                    s, e = (int(x, 16) for x in parts[0].split("-"))
                    path = parts[5].strip() if len(parts) > 5 else ""
                    cur = {"s": s, "e": e, "path": path, "pdirty": 0, "anon": 0}
                elif cur is not None:
                    if line.startswith("Private_Dirty:"):
                        cur["pdirty"] = int(line.split()[1])
                    elif line.startswith("Anonymous:"):
                        cur["anon"] = int(line.split()[1])
                    elif line.startswith("VmFlags:"):
                        if cur["path"].startswith("/") and cur["pdirty"] == 0 and cur["anon"] == 0:
                            clean.append((cur["s"], cur["e"]))
                        cur = None
    except OSError:
        return []
    return clean


def _is_clean_file_backed(addr: int, length: int, clean_vmas: list[tuple[int, int]]) -> bool:
    end = addr + length
    for vs, ve in clean_vmas:
        if addr >= vs and end <= ve:
            return True
    return False


def _module_storage_ranges(mod, exclude_ptrs=(), clean_vmas=None):
    if not clean_vmas:
        return []
    seen = set(exclude_ptrs)
    ranges = []
    for p in mod.parameters():
        u = p.untyped_storage()
        ptr, nb = u.data_ptr(), u.nbytes()
        if ptr in seen or nb < _PAGE:
            continue
        seen.add(ptr)
        rng = _page_aligned_range(ptr, nb)
        if rng is not None and _is_clean_file_backed(rng[0], rng[1], clean_vmas):
            ranges.append(rng)
    return ranges


class WeightStreamer:
    """Sub-layer page reclamation for clean file-backed mmap weights on Linux CPU, plus optional
    pinned-CPU layer streaming on CUDA when weight_streaming='layer' is explicitly requested."""

    def __init__(self, model, mode: str = "auto", vocab_chunk: int = VOCAB_CHUNK):
        self.model = model
        self.vocab_chunk = vocab_chunk
        param = next(model.parameters())
        self.device = param.device
        self.is_cpu = self.device.type == "cpu"
        self._madvise = _get_madvise() if self.is_cpu else None
        self.wte_range = None
        self.wte_chunk_ranges = []
        self.sublayer_ranges = []
        self.all_ranges = []

        if mode == "auto":
            mode = "idle" if (self.is_cpu and self._madvise is not None) else "off"
        self.mode = mode
        self._pinned_cpu_params: list[list[tuple[torch.nn.Parameter, torch.Tensor]]] = []

        if self.is_cpu and self._madvise is not None and mode in ("layer", "idle"):
            clean_vmas = _clean_file_vmas()
            if clean_vmas:
                wte_w = model.lm_head.weight
                wte_u = wte_w.untyped_storage()
                wte_ptr = wte_u.data_ptr()
                wr = _page_aligned_range(wte_ptr, wte_u.nbytes())
                if wr is not None and _is_clean_file_backed(wr[0], wr[1], clean_vmas):
                    self.wte_range = wr
                    V = wte_w.shape[0]
                    row_bytes = wte_w.stride(0) * wte_w.element_size()
                    for v0 in range(0, V, vocab_chunk):
                        v1 = min(v0 + vocab_chunk, V)
                        rng = _page_aligned_range(wte_ptr + v0 * row_bytes, (v1 - v0) * row_bytes)
                        self.wte_chunk_ranges.append((v0, v1, rng))
                for block in model.transformer.h:
                    c_attn_r = _module_storage_ranges(block.attn.c_attn, exclude_ptrs=(wte_ptr,), clean_vmas=clean_vmas)
                    c_proj_r = _module_storage_ranges(block.attn.c_proj, exclude_ptrs=(wte_ptr,), clean_vmas=clean_vmas)
                    if hasattr(block.mlp, "c_fc") and hasattr(block.mlp, "c_proj"):
                        mlp_fc_r = _module_storage_ranges(block.mlp.c_fc, exclude_ptrs=(wte_ptr,), clean_vmas=clean_vmas)
                        mlp_proj_r = _module_storage_ranges(block.mlp.c_proj, exclude_ptrs=(wte_ptr,), clean_vmas=clean_vmas)
                        mlp_all_r = mlp_fc_r + mlp_proj_r
                    else:
                        mlp_fc_r = []
                        mlp_proj_r = []
                        mlp_all_r = _module_storage_ranges(block.mlp, exclude_ptrs=(wte_ptr,), clean_vmas=clean_vmas)
                    self.sublayer_ranges.append((c_attn_r, c_proj_r, mlp_fc_r, mlp_proj_r, mlp_all_r))
                self.all_ranges = _module_storage_ranges(model, clean_vmas=clean_vmas)
        elif (not self.is_cpu) and mode == "layer":
            # Keep persistent pinned CPU copies of each block's parameters so enter_block does a
            # 1-way non-blocking H2D copy and exit_block drops the GPU ref without losing pinning
            # or copying weights back to CPU.
            for block in model.transformer.h:
                layer_entries = []
                for p in block.parameters():
                    cpu_pinned = p.data.detach().to("cpu").pin_memory()
                    p.data = cpu_pinned
                    layer_entries.append((p, cpu_pinned))
                self._pinned_cpu_params.append(layer_entries)

    def _advise(self, ranges) -> None:
        if self._madvise is None or not ranges:
            return
        for addr, length in ranges:
            self._madvise(addr, length, _MADV_DONTNEED)

    def release_wte(self) -> None:
        if self.is_cpu and self.mode == "layer" and self.wte_range is not None and self._madvise is not None:
            self._madvise(self.wte_range[0], self.wte_range[1], _MADV_DONTNEED)

    def enter_block(self, unique_layer: int) -> None:
        if (not self.is_cpu) and self.mode == "layer" and self._pinned_cpu_params:
            for p, cpu_pinned in self._pinned_cpu_params[unique_layer]:
                p.data = cpu_pinned.to(self.device, non_blocking=True)

    def release_c_attn(self, unique_layer: int) -> None:
        if self.is_cpu and self.mode == "layer" and self.sublayer_ranges:
            self._advise(self.sublayer_ranges[unique_layer][0])

    def release_attn_proj(self, unique_layer: int) -> None:
        if self.is_cpu and self.mode == "layer" and self.sublayer_ranges:
            self._advise(self.sublayer_ranges[unique_layer][1])

    def release_mlp_fc(self, unique_layer: int) -> None:
        if self.is_cpu and self.mode == "layer" and self.sublayer_ranges:
            self._advise(self.sublayer_ranges[unique_layer][2])

    def release_mlp_proj(self, unique_layer: int) -> None:
        if self.is_cpu and self.mode == "layer" and self.sublayer_ranges:
            self._advise(self.sublayer_ranges[unique_layer][3])

    def release_mlp_all(self, unique_layer: int) -> None:
        if self.is_cpu and self.mode == "layer" and self.sublayer_ranges:
            self._advise(self.sublayer_ranges[unique_layer][4])

    def exit_block(self, unique_layer: int) -> None:
        if (not self.is_cpu) and self.mode == "layer" and self._pinned_cpu_params:
            for p, cpu_pinned in self._pinned_cpu_params[unique_layer]:
                p.data = cpu_pinned

    def release_all(self) -> None:
        if self.is_cpu and self.mode in ("layer", "idle"):
            self._advise(self.all_ranges)

    def chunked_lm_head(self, h: torch.Tensor) -> torch.Tensor:
        """Compute F.linear(h, lm_head.weight) in vocab chunks (releasing clean file-backed pages
        immediately on CPU) and return float32 logits."""
        w = self.model.lm_head.weight
        if h.dtype != w.dtype:
            h = h.to(w.dtype)
        if not (self.is_cpu and self.mode == "layer" and self.wte_chunk_ranges and self._madvise is not None):
            return F.linear(h, w).float()
        N, V = h.shape[0], w.shape[0]
        out = torch.empty((N, V), dtype=torch.float32, device=h.device)
        for v0, v1, rng in self.wte_chunk_ranges:
            out[:, v0:v1] = F.linear(h, w[v0:v1]).float()
            if rng is not None:
                self._madvise(rng[0], rng[1], _MADV_DONTNEED)
        return out


# ---------------------------------------------------------------- chunked in-place helpers


def _apply_rope_chunk(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact RoPE matching model.apply_rope on a small token chunk (minimises temporary allocations)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos[..., :half]
    s = sin[..., :half]
    o1 = (x1 * c + (-x2) * s).type_as(x)
    o2 = (x2 * c + x1 * s).type_as(x)
    x[..., :half] = o1
    x[..., half:] = o2
    return x


def _run_mlp_chunked_inplace(block, x: torch.Tensor, chunk_size: int) -> None:
    """Apply x += block.mlp(block.ln_2(x)) in token chunks with in-place SwiGLU/GELU."""
    T = x.shape[0]
    mlp = block.mlp
    ln_2 = block.ln_2
    is_moe = getattr(block, "is_moe", False)
    is_swiglu = (not is_moe) and type(mlp).__name__ == "SwiGLUMLP"
    is_gelu = (not is_moe) and type(mlp).__name__ == "MLP"

    for s in range(0, T, chunk_size):
        e = min(s + chunk_size, T)
        h = ln_2(x[s:e])
        if is_swiglu:
            fc = mlp.c_fc(h)
            del h
            gate, up = fc.chunk(2, dim=-1)
            F.silu(gate, inplace=True)
            gate.mul_(up)
            out = mlp.c_proj(gate)
            del fc, gate, up
            x[s:e].add_(out)
            del out
        elif is_gelu:
            fc = mlp.c_fc(h)
            del h
            fc = mlp.gelu(fc)
            out = mlp.c_proj(fc)
            del fc
            x[s:e].add_(out)
            del out
        else:
            h_in = h.unsqueeze(0)
            del h
            if is_moe:
                h_out, _ = mlp(h_in)
            else:
                h_out = mlp(h_in)
            x[s:e].add_(h_out[0])
            del h_in, h_out


# ---------------------------------------------------------------- model runner


class ModelRunner:
    def __init__(
        self,
        model,
        num_blocks: int,
        block_size: int,
        loop_r: int = 0,
        slab_blocks: int = 32,
        weight_streaming: str = "auto",
    ):
        self.model = model.eval()
        cfg = model.config
        self.n_layer, self.n_head, self.n_embd = cfg.n_layer, cfg.n_head, cfg.n_embd
        self.head_size = cfg.n_embd // cfg.n_head
        self.block_size = block_size
        self.loop_r = loop_r if loop_r > 0 else cfg.loop_r_infer
        self.num_kv_layers = model.num_kv_layers(self.loop_r)
        param = next(model.parameters())
        self.device, self.dtype = param.device, param.dtype

        self.kv_pool = SlabKVPool(
            self.num_kv_layers, num_blocks, block_size, self.n_head, self.head_size,
            self.dtype, self.device, slab_blocks=slab_blocks,
        )
        shape = (self.num_kv_layers, num_blocks, block_size, self.n_head, self.head_size)
        self.k_cache = _KVViewProxy(shape, self.dtype, self.device, self.kv_pool.esize)
        self.v_cache = _KVViewProxy(shape, self.dtype, self.device, self.kv_pool.esize)
        self.streamer = WeightStreamer(model, mode=weight_streaming, vocab_chunk=VOCAB_CHUNK)

    def kv_cache_bytes(self) -> int:
        return self.kv_pool.capacity_bytes()

    def release_idle_weights(self) -> None:
        self.streamer.release_all()

    def _prepare(self, items: list[BatchItem]):
        """Flatten the items into packed tensors, per-sequence metadata, and precomputed slab write plans."""
        bs = self.block_size
        sb = self.kv_pool.slab_blocks
        chunk = TOKEN_CHUNK
        ids, pos, slots, seq_idx, tok_idx = [], [], [], [], []
        ctx_lens, query_lens, blks_list = [], [], []
        for b, it in enumerate(items):
            n = len(it.token_ids)
            clen = it.start_pos + n
            nb = (clen + bs - 1) // bs
            ids += it.token_ids
            bt = it.block_table
            sp = it.start_pos
            for t in range(n):
                p = sp + t
                pos.append(p)
                slots.append(bt[p // bs] * bs + p % bs)
            seq_idx += [b] * n
            tok_idx += range(n)
            ctx_lens.append(clen)
            query_lens.append(n)
            blks_list.append(list(bt[:nb]))
        max_blocks = max(len(it.block_table) for it in items)
        tables = [it.block_table + [0] * (max_blocks - len(it.block_table)) for it in items]

        def t(x):
            return torch.tensor(x, dtype=torch.long, device=self.device)

        # Precompute per-chunk slab write plans once in Python (zero GPU-CPU syncs across all layers)
        T = len(slots)
        chunk_plans = []
        for s in range(0, T, chunk):
            e = min(s + chunk, T)
            by_slab = {}
            touched_blks = set()
            for idx_in_chunk, slot in enumerate(slots[s:e]):
                blk = slot // bs
                touched_blks.add(blk)
                sid = blk // sb
                local_slot = (blk - sid * sb) * bs + (slot % bs)
                entry = by_slab.get(sid)
                if entry is None:
                    by_slab[sid] = ([local_slot], [idx_in_chunk])
                else:
                    entry[0].append(local_slot)
                    entry[1].append(idx_in_chunk)
            if len(by_slab) == 1:
                sid, (lslots, _) = next(iter(by_slab.items()))
                plan = (tuple(touched_blks), ((sid, t(lslots), None),))
            else:
                entries = tuple((sid, t(lslots), t(cidxs)) for sid, (lslots, cidxs) in by_slab.items())
                plan = (tuple(touched_blks), entries)
            chunk_plans.append(plan)

        meta = AttnMetadata(
            slot_mapping=t(slots), block_tables=t(tables), ctx_lens=t(ctx_lens), query_lens=t(query_lens),
            seq_idx=t(seq_idx), tok_idx=t(tok_idx), max_query_len=max(query_lens), max_ctx_len=max(ctx_lens),
        )
        meta._q_lens_py = query_lens
        meta._c_lens_py = ctx_lens
        meta._blks_py = blks_list
        meta._chunk_masks = {}
        meta._chunk_write_plans = chunk_plans
        return t(ids), t(pos), meta

    @torch.inference_mode()
    def forward(self, items: list[BatchItem], logits_indices: list[int], return_hidden: bool = False) -> torch.Tensor:
        """Run the packed batch, writing every new token's K/V into the slab pool.
        Returns float32 logits (len(logits_indices), vocab), or native-dtype ln_f hidden states
        (len(logits_indices), n_embd) when return_hidden=True."""
        m = self.model
        cfg = m.config
        chunk = TOKEN_CHUNK
        kv_pool = self.kv_pool
        streamer = self.streamer

        input_ids, positions, meta = self._prepare(items)
        T, nh, hs = input_ids.numel(), self.n_head, self.head_size
        C_dim = self.n_embd
        chunk_plans = meta._chunk_write_plans

        x = m.transformer.wte(input_ids)  # (T, C)
        streamer.release_wte()
        del input_ids
        if cfg.pos_emb == "learned":
            x.add_(m.transformer.wpe(positions))
            rope_cos = rope_sin = None
        else:
            rope_cos, rope_sin = m.rope_cos, m.rope_sin

        v1 = None

        def run_block(block, unique_layer: int, kv_layer: int, x_in: torch.Tensor, v1_in):
            streamer.enter_block(unique_layer)
            attn = block.attn
            q_all = torch.empty((T, nh, hs), dtype=x_in.dtype, device=x_in.device)
            if cfg.value_residual and unique_layer == 0:
                v1_out = torch.empty((T, nh, hs), dtype=x_in.dtype, device=x_in.device)
            else:
                v1_out = v1_in

            mark = kv_layer == 0
            for ci, s in enumerate(range(0, T, chunk)):
                e = min(s + chunk, T)
                n_c = e - s
                h = block.ln_1(x_in[s:e])
                qkv = attn.c_attn(h)
                del h
                q_c, k_c, v_c = qkv.split(C_dim, dim=-1)
                q_c = q_c.view(n_c, nh, hs)
                k_c = k_c.view(n_c, nh, hs)
                v_c = v_c.view(n_c, nh, hs)
                if cfg.qk_norm:
                    q_c = attn.q_norm(q_c)
                    k_c = attn.k_norm(k_c)
                if cfg.value_residual:
                    if unique_layer == 0:
                        v1_out[s:e].copy_(v_c)
                    else:
                        v_c = (attn.v_lambda * v_c + (1.0 - attn.v_lambda) * v1_in[s:e]).type_as(v_c)
                if rope_cos is not None:
                    pos_c = positions[s:e]
                    cos_c = rope_cos[pos_c].unsqueeze(1)
                    sin_c = rope_sin[pos_c].unsqueeze(1)
                    q_c = _apply_rope_chunk(q_c, cos_c, sin_c)
                    k_c = _apply_rope_chunk(k_c, cos_c, sin_c)
                    del pos_c, cos_c, sin_c
                kv_pool.write_kv_planned(kv_layer, k_c, v_c, chunk_plans[ci], mark_touched=mark)
                q_all[s:e].copy_(q_c)
                del qkv, q_c, k_c, v_c

            streamer.release_c_attn(unique_layer)

            y = slab_paged_attention(q_all, kv_pool, kv_layer, meta)
            del q_all

            y_flat = y.reshape(T, C_dim)
            for s in range(0, T, chunk):
                e = min(s + chunk, T)
                x_in[s:e].add_(attn.c_proj(y_flat[s:e]))
            del y, y_flat

            streamer.release_attn_proj(unique_layer)

            mlp = block.mlp
            is_moe = getattr(block, "is_moe", False)
            if T <= chunk and (not is_moe) and type(mlp).__name__ == "SwiGLUMLP":
                h = block.ln_2(x_in)
                fc = mlp.c_fc(h)
                del h
                streamer.release_mlp_fc(unique_layer)
                gate, up = fc.chunk(2, dim=-1)
                F.silu(gate, inplace=True)
                gate.mul_(up)
                out_m = mlp.c_proj(gate)
                del fc, gate, up
                streamer.release_mlp_proj(unique_layer)
                x_in.add_(out_m)
                del out_m
            else:
                _run_mlp_chunked_inplace(block, x_in, chunk)
                streamer.release_mlp_all(unique_layer)

            streamer.exit_block(unique_layer)
            return x_in, v1_out

        if cfg.loop == "none":
            for layer, block in enumerate(m.transformer.h):
                x, v1 = run_block(block, layer, layer, x, v1)
        else:
            P, R = cfg.loop_prelude, cfg.loop_recur
            r = self.loop_r
            blocks = m.transformer.h
            for p in range(P):
                x, v1 = run_block(blocks[p], p, p, x, v1)
            e_state = x
            h = x
            for i in range(r):
                h = m.transformer.inj_norm(h + e_state)  # allocates a new tensor; e_state is never mutated
                for j in range(R):
                    h, _ = run_block(blocks[P + j], P + j, P + i * R + j, h, v1)
            del e_state
            for c_idx in range(P + R, cfg.n_layer):
                kv_slot = P + r * R + (c_idx - P - R)
                h, v1 = run_block(blocks[c_idx], c_idx, kv_slot, h, v1)
            x = h

        if not logits_indices:
            cols = C_dim if return_hidden else cfg.vocab_size
            dt = x.dtype if return_hidden else torch.float32
            return torch.empty((0, cols), dtype=dt, device=self.device)
        idx = torch.tensor(logits_indices, dtype=torch.long, device=self.device)
        sel = m.transformer.ln_f(x[idx])
        del x, positions, meta, idx
        if return_hidden:
            return sel
        return streamer.chunked_lm_head(sel)

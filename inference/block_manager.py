"""
Paged KV-cache bookkeeping: which physical blocks each sequence owns, plus a bounded
2Q Ghost-SLRU prefix cache.

The KV cache is a pool of num_blocks fixed-size blocks (block_size tokens each). A sequence's
block_table maps its logical block i (tokens [i*bs, (i+1)*bs)) to a physical block id, so a
sequence's K/V need not be contiguous and memory is handed out one block at a time.

Prefix caching & bounded residency (Ghost-SLRU):
  - When a block is full, it is published under chain hash h_i = hash(h_{i-1}, tokens of block i),
    so later requests sharing that prefix point at the existing physical block (ref_count > 1).
  - Freed blocks are partitioned into two bounded resident segments:
      * `protected` (cap max_resident_free_blocks): blocks hit in-flight, hit from cache, or
        re-seen after appearing in the bounded `ghost` hash history (proven reusable prefixes).
      * `probation` (cap max_probation_blocks): first-time blocks kept briefly so immediate
        multi-turn follow-ups still hit without letting one-off traffic sweep the entire KV pool.
  - When either segment exceeds its cap, the LRU block is evicted from the prefix cache, its hash
    is recorded in `ghost` (~100 B vs ~1.1 MiB KV), `release_fn(block)` returns its pages/slab to
    the OS or CUDA allocator, and the clean block moves to the front of `free_blocks` for reuse.
"""

from collections import OrderedDict

from inference.sequence import Sequence


class BlockManager:
    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        enable_prefix_caching: bool = True,
        max_resident_free_blocks: int = 128,
        max_probation_blocks: int = 64,
        max_ghost_hashes: int = 2048,
    ):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.max_protected = max_resident_free_blocks
        self.max_probation = max_probation_blocks
        self.max_ghost = max_ghost_hashes

        self.ref_count = [0] * num_blocks
        self.block_hash: list[int | None] = [None] * num_blocks  # hash a full block is published under
        self.block_tokens: list[tuple | None] = [None] * num_blocks  # its tokens, to rule out hash collisions
        self.free_blocks: OrderedDict[int, None] = OrderedDict((b, None) for b in range(num_blocks))  # reuse order
        self.cached: dict[int, int] = {}  # hash -> block id
        self.num_cache_queries = 0  # prompt tokens looked up in the prefix cache
        self.num_cache_hits = 0  # ... and found

        # Bounded Ghost-SLRU resident-block tracking
        self.touched = [False] * num_blocks
        self.hits = [0] * num_blocks
        self.promoted = [False] * num_blocks
        self.probation: OrderedDict[int, None] = OrderedDict()  # resident free blocks never hit, LRU
        self.protected: OrderedDict[int, None] = OrderedDict()  # resident free blocks hit/promoted, LRU
        self.ghost: OrderedDict[int, None] = OrderedDict()  # LRU of evicted full-block hashes
        self.release_fn = None  # optional callback(block_id) to release backing pages/slabs
        self.num_released = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)

    def _forget_resident(self, block: int) -> None:
        self.probation.pop(block, None)
        self.protected.pop(block, None)

    def _remember_ghost(self, h: int | None) -> None:
        if h is None or self.max_ghost <= 0:
            return
        self.ghost[h] = None
        self.ghost.move_to_end(h)
        while len(self.ghost) > self.max_ghost:
            self.ghost.popitem(last=False)

    # ------------------------------------------------------------------ hashing
    def _block_hashes(self, seq: Sequence, num_full_blocks: int) -> list[int]:
        """Chain hashes of seq's first num_full_blocks blocks (computed once, then cached on seq)."""
        bs = self.block_size
        while len(seq.block_hashes) < num_full_blocks:
            i = len(seq.block_hashes)
            prev = seq.block_hashes[-1] if seq.block_hashes else None
            seq.block_hashes.append(hash((prev, tuple(seq.token_ids[i * bs:(i + 1) * bs]))))
        return seq.block_hashes

    # ------------------------------------------------------------------ allocation
    def _take(self, block: int) -> None:
        if self.ref_count[block] == 0:
            del self.free_blocks[block]
            self._forget_resident(block)
        self.hits[block] += 1
        self.promoted[block] = True
        self.ref_count[block] += 1

    def allocate_prefix(self, seq: Sequence, max_cached_tokens: int) -> int:
        """Point a fresh sequence at the longest run of cached blocks its tokens start with, using at most
        max_cached_tokens tokens (whole blocks only). Returns the number of tokens served from the cache."""
        assert not seq.block_table, "allocate_prefix is for a sequence that holds no blocks"
        if not self.enable_prefix_caching:
            return 0
        bs = self.block_size
        num_full = min(len(seq.token_ids), max_cached_tokens) // bs
        hashes = self._block_hashes(seq, num_full)
        hits = 0
        for i in range(num_full):
            block = self.cached.get(hashes[i])
            if block is None or self.block_tokens[block] != tuple(seq.token_ids[i * bs:(i + 1) * bs]):
                break  # a prefix cache: the first miss ends the match
            self._take(block)
            seq.block_table.append(block)
            hits += 1
        seq.num_registered_blocks = hits
        self.num_cache_queries += num_full * bs
        self.num_cache_hits += hits * bs
        return hits * bs

    def ensure_capacity(self, seq: Sequence, num_tokens: int) -> bool:
        """Give seq enough blocks to hold num_tokens tokens. All-or-nothing: False (and nothing
        allocated) if the pool is short."""
        need = self.blocks_needed(num_tokens) - len(seq.block_table)
        if need <= 0:
            return True
        if need > len(self.free_blocks):
            return False
        for _ in range(need):
            block, _ = self.free_blocks.popitem(last=False)  # clean / least recently freed first
            self._forget_resident(block)
            h = self.block_hash[block]
            if h is not None:  # evict its old content from the prefix cache
                if self.cached.get(h) == block:
                    del self.cached[h]
                self.block_hash[block] = None
                self.block_tokens[block] = None
            self.ref_count[block] = 1
            self.touched[block] = True
            self.hits[block] = 0
            self.promoted[block] = False
            seq.block_table.append(block)
        return True

    def _release_block(self, block: int, record_ghost: bool = True) -> None:
        h = self.block_hash[block]
        if h is not None:
            if record_ghost:
                self._remember_ghost(h)
            if self.cached.get(h) == block:
                del self.cached[h]
            self.block_hash[block] = None
            self.block_tokens[block] = None
        if self.release_fn is not None:
            self.release_fn(block)
        self.touched[block] = False
        self.hits[block] = 0
        self.promoted[block] = False
        self.free_blocks.move_to_end(block, last=False)  # reuse released clean blocks first
        self.num_released += 1

    def free(self, seq: Sequence) -> None:
        """Release all of seq's blocks. Hot blocks stay cached up to max_protected; cold blocks
        beyond max_probation are recorded in the ghost LRU and released back to the pool."""
        blocks = list(seq.block_table)
        for block in reversed(blocks):  # tail first, so the shared prefix is evicted last
            self.ref_count[block] -= 1
            assert self.ref_count[block] >= 0
            if self.ref_count[block] == 0:
                self.free_blocks[block] = None  # most recently freed = last to be evicted
        seq.block_table = []
        seq.num_registered_blocks = 0

        for block in reversed(blocks):
            if self.ref_count[block] == 0 and self.touched[block]:
                self._forget_resident(block)
                # Partial (unhashed) tail blocks can never be hit by the prefix cache: release straight away
                if (not self.enable_prefix_caching) or (self.block_hash[block] is None):
                    self._release_block(block, record_ghost=False)
                elif self.promoted[block] or self.hits[block] > 0:
                    self.protected[block] = None
                elif self.max_probation > 0:
                    self.probation[block] = None
                else:
                    self._release_block(block, record_ghost=True)

        while len(self.probation) > self.max_probation:
            blk, _ = self.probation.popitem(last=False)
            self._release_block(blk, record_ghost=True)
        while len(self.protected) > self.max_protected:
            blk, _ = self.protected.popitem(last=False)
            self._release_block(blk, record_ghost=True)

    # ------------------------------------------------------------------ prefix cache
    def register_full_blocks(self, seq: Sequence, num_valid_tokens: int) -> None:
        """Publish seq's full blocks whose K/V are computed and final (the first num_valid_tokens tokens)."""
        if not self.enable_prefix_caching:
            return
        bs = self.block_size
        num_full = min(num_valid_tokens, len(seq.block_table) * bs) // bs
        hashes = self._block_hashes(seq, num_full)
        for i in range(seq.num_registered_blocks, num_full):
            block = seq.block_table[i]
            if self.block_hash[block] is None:
                self.block_hash[block] = hashes[i]
                self.block_tokens[block] = tuple(seq.token_ids[i * bs:(i + 1) * bs])
                self.cached.setdefault(hashes[i], block)  # keep the first copy if two requests computed it
            h = self.block_hash[block]
            if h is not None and h in self.ghost:
                del self.ghost[h]
                self.promoted[block] = True
        seq.num_registered_blocks = max(seq.num_registered_blocks, num_full)

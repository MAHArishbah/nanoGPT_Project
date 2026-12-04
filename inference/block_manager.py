"""
Paged KV-cache bookkeeping: which physical blocks each sequence owns, plus the prefix cache.

The KV cache is a pool of num_blocks fixed-size blocks (block_size tokens each). A sequence's
block_table maps its logical block i (tokens [i*bs, (i+1)*bs)) to a physical block id, so a
sequence's K/V need not be contiguous and memory is handed out one block at a time.

Prefix caching: when a block is full, its tokens are known and its K/V depend only on those tokens
and everything before them. It is published under a chain hash  h_i = hash(h_{i-1}, tokens of block i),
so a later request whose prompt starts with the same tokens finds the same hashes and simply points
its block table at the existing blocks (ref_count > 1) instead of recomputing them. Only *full*
blocks are ever shared, and new tokens are always written into a sequence's own last block, so a
shared block is never written to (no copy-on-write needed).

Freed blocks keep their content and hash: they stay findable until the allocator needs the block
for something else. The free list is an LRU: blocks freed longest ago are reused (evicted) first,
and a sequence's blocks are freed last-block-first so its prefix outlives its tail.
"""

from collections import OrderedDict

from inference.sequence import Sequence


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, enable_prefix_caching: bool = True):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.ref_count = [0] * num_blocks
        self.block_hash: list[int | None] = [None] * num_blocks  # hash a full block is published under
        self.block_tokens: list[tuple | None] = [None] * num_blocks  # its tokens, to rule out hash collisions
        self.free_blocks: OrderedDict[int, None] = OrderedDict((b, None) for b in range(num_blocks))  # LRU order
        self.cached: dict[int, int] = {}  # hash -> block id
        self.num_cache_queries = 0  # prompt tokens looked up in the prefix cache
        self.num_cache_hits = 0  # ... and found

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)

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
            block, _ = self.free_blocks.popitem(last=False)  # least recently freed
            h = self.block_hash[block]
            if h is not None:  # evict its old content from the prefix cache
                if self.cached.get(h) == block:
                    del self.cached[h]
                self.block_hash[block] = None
                self.block_tokens[block] = None
            self.ref_count[block] = 1
            seq.block_table.append(block)
        return True

    def free(self, seq: Sequence) -> None:
        """Release all of seq's blocks. Full, published blocks stay in the prefix cache until reused."""
        for block in reversed(seq.block_table):  # tail first, so the shared prefix is evicted last
            self.ref_count[block] -= 1
            assert self.ref_count[block] >= 0
            if self.ref_count[block] == 0:
                self.free_blocks[block] = None  # most recently freed = last to be evicted
        seq.block_table = []
        seq.num_registered_blocks = 0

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
        seq.num_registered_blocks = max(seq.num_registered_blocks, num_full)

"""
Continuous batching with chunked prefill: decide, every step, which sequences run and how many of
their tokens go through the model.

Each step has a token budget (max_num_batched_tokens) shared by everyone:
  1. Running sequences first, oldest first. A decoding sequence needs 1 token (plus k draft tokens
     with speculative decoding); one still in prefill takes as much of its remaining prompt as the
     budget allows (a *chunk*), so a long prompt never stalls the decoders for a whole step.
  2. Then waiting sequences are admitted while budget, batch slots (max_num_seqs) and KV blocks last.
     On admission the prefix cache is checked first, so cached prompt blocks cost nothing.
Sequences join and leave the running batch on any step: that is continuous batching.

When the KV pool runs out, the most recently admitted running sequence is preempted: its blocks are
freed and it goes back to the front of the waiting queue, to be recomputed later (its full blocks
usually survive in the prefix cache, which makes the recompute cheap).
"""

from collections import deque
from dataclasses import dataclass

from inference.block_manager import BlockManager
from inference.config import EngineConfig
from inference.sequence import Sequence, SeqStatus


@dataclass
class ScheduledSeq:
    seq: Sequence
    num_tokens: int  # uncomputed tokens of token_ids to run this step
    num_spec: int = 0  # draft tokens to propose and verify on top (speculative decoding)


class Scheduler:
    def __init__(self, config: EngineConfig, block_manager: BlockManager, max_model_len: int):
        self.config = config
        self.bm = block_manager
        self.max_model_len = max_model_len
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def _num_spec(self, seq: Sequence) -> int:
        """Draft tokens for a decoding sequence: never past the model's context or the request's max_tokens."""
        k = self.config.num_spec_tokens
        room = self.max_model_len - len(seq.token_ids)  # positions left for the drafts' K/V
        left = seq.params.max_tokens - seq.num_output - 1  # one token always comes from the target
        return max(0, min(k, room, left))

    def _preempt(self, seq: Sequence) -> None:
        self.bm.free(seq)
        seq.num_computed = seq.draft_num_computed = 0
        seq.status = SeqStatus.WAITING
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)

    def schedule(self) -> list[ScheduledSeq]:
        cfg = self.config
        budget = cfg.max_num_batched_tokens
        scheduled: list[ScheduledSeq] = []
        preempted = False

        # 1. running sequences, oldest first
        i = 0
        while i < len(self.running) and budget > 0:
            seq = self.running[i]
            remaining = seq.num_uncomputed
            spec = self._num_spec(seq) if remaining == 1 else 0
            if remaining + spec > budget and not cfg.enable_chunked_prefill:
                break
            if remaining == 1 and 1 + spec > budget:
                spec = max(0, budget - 1)
            n = min(remaining, budget - spec)
            # make room in the KV pool, preempting from the back of the running list if needed
            while not self.bm.ensure_capacity(seq, seq.num_computed + n + spec):
                victim = self.running.pop()
                self._preempt(victim)
                preempted = True
                if victim is seq:
                    break
            else:
                scheduled.append(ScheduledSeq(seq, n, spec))
                budget -= n + spec
                i += 1
                continue
            break  # seq preempted itself: nothing behind it is left either

        # 2. admit waiting sequences (not in a step that had to preempt: memory is tight)
        while self.waiting and budget > 0 and len(self.running) < cfg.max_num_seqs and not preempted:
            seq = self.waiting[0]
            if not seq.block_table:
                # always compute at least the last token (its logits produce the next one), and the token
                # before the first prompt token to score (its logits score it)
                limit = len(seq.token_ids) - 1
                if seq.params.prompt_logprobs_from is not None:
                    limit = min(limit, seq.params.prompt_logprobs_from - 1)
                seq.num_computed = self.bm.allocate_prefix(seq, max(0, limit))
                seq.draft_num_computed = seq.num_computed
                seq.num_cached_tokens = seq.num_computed
            remaining = seq.num_uncomputed
            n = min(remaining, budget) if cfg.enable_chunked_prefill else remaining
            if n > budget or not self.bm.ensure_capacity(seq, seq.num_computed + n):
                self.bm.free(seq)  # undo the prefix lookup; the blocks stay cached
                seq.num_computed = seq.draft_num_computed = 0
                break
            self.waiting.popleft()
            seq.status = SeqStatus.RUNNING
            self.running.append(seq)
            scheduled.append(ScheduledSeq(seq, n, 0))
            budget -= n
        return scheduled

    def finish(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self.bm.free(seq)

    def abort(self, seq: Sequence) -> None:
        """Drop seq wherever it is (waiting or running) and free its blocks."""
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
        self.bm.free(seq)

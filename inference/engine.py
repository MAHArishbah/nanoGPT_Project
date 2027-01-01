"""
LLMEngine: an offline/online inference engine for the models in model.py, vLLM style.

    engine = LLMEngine(model, EngineConfig(...), draft_model=None)
    outs = engine.generate([prompt_ids, ...], SamplingParams(max_tokens=64, temperature=0))
or, streaming:
    rid = engine.add_request(prompt_ids, params)
    while engine.has_unfinished():
        for out in engine.step(): ...   # out.new_token_ids for each request that produced tokens

One step = schedule (scheduler.py) -> one packed forward for every scheduled sequence (prefill chunks
and decode tokens together) -> sample -> append tokens, publish full blocks to the prefix cache, free
finished sequences. With a draft model and num_spec_tokens = k, decoding sequences take the
speculative path instead: the draft proposes k tokens, the target checks all of them in one forward,
and rejection sampling keeps the output distribution exactly the target's.
"""

import ctypes
import os
import sys
import time

import torch

from inference.block_manager import BlockManager
from inference.config import EngineConfig, SamplingParams
from inference.model_runner import BatchItem, ModelRunner
from inference.sampler import probs, rejection_sample, sample
from inference.scheduler import ScheduledSeq, Scheduler
from inference.sequence import RequestOutput, Sequence, SeqStatus, StepOutput

SCORE_CHUNK = int(os.environ.get("NANOGPT_SCORE_CHUNK", "128"))


def _get_malloc_trim():
    if not sys.platform.startswith("linux"):
        return None
    try:
        return ctypes.CDLL("libc.so.6").malloc_trim
    except (OSError, AttributeError):
        return None


_MALLOC_TRIM = _get_malloc_trim()


# def kv_bytes_per_block(model, block_size: int) -> int:
def kv_bytes_per_block(model, block_size: int, loop_r: int = 0) -> int:
    """K and V of block_size tokens across all KV layers: 2 * num_kv_layers * block_size * n_embd * bytes per value."""
    cfg = model.config
    # return 2 * cfg.n_layer * block_size * cfg.n_embd * next(model.parameters()).element_size()
    r = loop_r if loop_r > 0 else None
    return 2 * model.num_kv_layers(r) * block_size * cfg.n_embd * next(model.parameters()).element_size()


class LLMEngine:
    def __init__(self, model, config: EngineConfig | None = None, draft_model=None):
        self.config = config = config or EngineConfig()
        self.max_model_len = model.config.block_size
        k = config.num_spec_tokens
        if k > 0 and draft_model is None:
            raise ValueError("num_spec_tokens > 0 needs a draft_model")
        if draft_model is not None:
            if draft_model.config.vocab_size != model.config.vocab_size:
                raise ValueError("the draft and target models must share the vocabulary")
            if draft_model.config.block_size < self.max_model_len:
                raise ValueError("the draft model's context must be at least the target's")
        blocks_per_seq = -(-(self.max_model_len + k) // config.block_size)
        num_blocks = config.num_blocks
        if not num_blocks and config.kv_cache_gb > 0:
            # num_blocks = int(config.kv_cache_gb * 1e9) // sum(
            #     kv_bytes_per_block(m, config.block_size) for m in (model, draft_model) if m is not None)
            num_blocks = int(config.kv_cache_gb * 1e9) // sum(
                kv_bytes_per_block(m, config.block_size, config.loop_r) for m in (model, draft_model) if m is not None)
        num_blocks = num_blocks or config.max_num_seqs * blocks_per_seq
        if num_blocks < blocks_per_seq:
            raise ValueError(f"num_blocks={num_blocks} cannot hold even one full-length sequence ({blocks_per_seq})")
        if config.max_num_batched_tokens < 1 + k:
            raise ValueError("max_num_batched_tokens must fit one decode token plus the draft tokens")
        if not config.enable_chunked_prefill and config.max_num_batched_tokens < self.max_model_len:
            raise ValueError("without chunked prefill the token budget must fit a whole prompt (max_model_len)")

        max_probation = (
            max(1, self.max_model_len // config.block_size)
            if config.max_probation_blocks < 0 else config.max_probation_blocks
        )
        self.block_manager = BlockManager(
            num_blocks,
            config.block_size,
            config.enable_prefix_caching,
            max_resident_free_blocks=config.max_resident_free_blocks,
            max_probation_blocks=max_probation,
        )
        self.runner = ModelRunner(
            model,
            num_blocks,
            config.block_size,
            loop_r=config.loop_r,
            slab_blocks=config.kv_slab_blocks,
            weight_streaming=config.weight_streaming,
        )
        self.draft = (
            ModelRunner(
                draft_model,
                num_blocks,
                config.block_size,
                loop_r=config.loop_r,
                slab_blocks=config.kv_slab_blocks,
                weight_streaming=config.weight_streaming,
            )
            if draft_model is not None else None
        )
        runners = [r for r in (self.runner, self.draft) if r is not None]
        self.block_manager.release_fn = lambda blk: [r.kv_pool.release_block(blk) for r in runners]
        self.scheduler = Scheduler(config, self.block_manager, self.max_model_len)
        self.seqs: dict[int, Sequence] = {}
        self._next_id = 0
        self.stats = dict(steps=0, prompt_tokens=0, prompt_tokens_computed=0, output_tokens=0,
                          spec_steps=0, spec_proposed=0, spec_accepted=0)

    # ------------------------------------------------------------------ requests
    def add_request(self, prompt_ids: list[int], params: SamplingParams | None = None) -> int:
        params = params or SamplingParams()
        if not prompt_ids:
            raise ValueError("empty prompt")
        if len(prompt_ids) > self.max_model_len or (params.max_tokens > 0 and len(prompt_ids) >= self.max_model_len):
            raise ValueError(f"prompt of {len(prompt_ids)} tokens leaves no room in max_model_len={self.max_model_len}")
        if params.prompt_logprobs_from is not None and not 1 <= params.prompt_logprobs_from < len(prompt_ids):
            raise ValueError("prompt_logprobs_from must point inside the prompt, after its first token")
        rid = self._next_id
        self._next_id += 1
        seq = Sequence(rid, prompt_ids, params, time.perf_counter())
        self.seqs[rid] = seq
        self.scheduler.add(seq)
        self.stats["prompt_tokens"] += len(prompt_ids)
        return rid

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    def get_output(self, rid: int) -> RequestOutput:
        s = self.seqs[rid]
        return RequestOutput(rid, s.token_ids[:s.prompt_len], s.output_ids, s.finish_reason, list(s.prompt_logprobs),
                             s.arrival_time, s.first_token_time, s.finish_time, s.num_cached_tokens, s.num_preemptions)

    def abort_request(self, rid: int) -> bool:
        """Stop a request now (client gone, stop string matched...): it leaves the batch and its blocks are
        freed. Full blocks it published stay in the prefix cache. Returns False if it had already finished."""
        seq = self.seqs.get(rid)
        if seq is None or seq.is_finished:
            return False
        self.scheduler.abort(seq)
        seq.status = SeqStatus.FINISHED
        seq.finish_reason = "abort"
        seq.finish_time = time.perf_counter()
        return True

    def release(self, rid: int) -> RequestOutput:
        """The final output of a finished request, forgetting it (a long-running server must, or seqs grows)."""
        out = self.get_output(rid)
        del self.seqs[rid]
        return out

    def generate(self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams] | None = None
                 ) -> list[RequestOutput]:
        """Run a batch of prompts to completion (all arrive at once) and return their outputs in order."""
        params_list = params if isinstance(params, list) else [params] * len(prompts)
        rids = [self.add_request(p, sp) for p, sp in zip(prompts, params_list)]
        while self.has_unfinished():
            self.step()
        return [self.release(r) for r in rids]

    # ------------------------------------------------------------------ one step
    def step(self) -> list[StepOutput]:
        scheduled = self.scheduler.schedule()
        if not scheduled:
            if self.has_unfinished():
                raise RuntimeError("no sequence could be scheduled: the KV pool or token budget is too small")
            return []
        self.stats["steps"] += 1
        new_tokens: dict[int, list[int]] = {}
        normal = [s for s in scheduled if s.num_spec == 0]
        spec = [s for s in scheduled if s.num_spec > 0]
        if normal:
            self._run_normal(normal, new_tokens)
        if spec:
            self._run_spec(spec, new_tokens)
        out = self._postprocess(scheduled, new_tokens)
        if not self.has_unfinished():
            self.runner.release_idle_weights()
            self.runner.kv_pool.maybe_empty_cuda_cache()
            if self.draft is not None:
                self.draft.release_idle_weights()
                self.draft.kv_pool.maybe_empty_cuda_cache()
            if _MALLOC_TRIM is not None:
                _MALLOC_TRIM(0)
        return out

    def _wants_token(self, seq: Sequence, end: int) -> bool:
        """After computing tokens up to end, does seq sample a new token now?"""
        return end == len(seq.token_ids) and seq.num_output < seq.params.max_tokens

    def _run_normal(self, items: list[ScheduledSeq], new_tokens: dict) -> None:
        """Prefill chunks and plain decode steps: one packed forward of the target (and the draft, to keep
        its cache in step), then sample where a sequence has computed all its tokens."""
        batch, logit_rows, sample_rows, score_rows = [], [], {}, []
        offset = 0
        for it in items:
            seq, start, n = it.seq, it.seq.num_computed, it.num_tokens
            batch.append(BatchItem(seq.token_ids[start:start + n], start, seq.block_table))
            # prompt logprobs: the logits at position p score token p + 1
            frm = seq.params.prompt_logprobs_from
            if frm is not None:
                for p in range(max(start, frm - 1), min(start + n, seq.prompt_len - 1)):
                    score_rows.append((seq, len(logit_rows), seq.token_ids[p + 1]))
                    logit_rows.append(offset + p - start)
            if self._wants_token(seq, start + n):
                sample_rows[seq.seq_id] = len(logit_rows)
                logit_rows.append(offset + n - 1)
            if start < seq.prompt_len:
                self.stats["prompt_tokens_computed"] += min(n, seq.prompt_len - start)
            offset += n

        if score_rows or sample_rows:
            hidden = self.runner.forward(batch, logit_rows, return_hidden=True)
        else:
            self.runner.forward(batch, logit_rows)  # mid-prompt chunk: K/V only
            hidden = None
        if score_rows:
            dev = hidden.device
            rows = torch.tensor([r for _, r, _ in score_rows], dtype=torch.long, device=dev)
            targets = torch.tensor([t for _, _, t in score_rows], dtype=torch.long, device=dev)
            with torch.inference_mode():
                for i in range(0, len(score_rows), SCORE_CHUNK):
                    logits_c = self.runner.streamer.chunked_lm_head(hidden[rows[i:i + SCORE_CHUNK]])
                    logp = torch.log_softmax(logits_c, dim=-1)
                    del logits_c
                    vals = logp.gather(1, targets[i:i + SCORE_CHUNK, None])[:, 0].tolist()
                    for (seq, _, _), val in zip(score_rows[i:i + SCORE_CHUNK], vals):
                        seq.prompt_logprobs.append(val)
                    del logp
        if sample_rows:
            dev = hidden.device
            sel = sorted(sample_rows.values())
            pos = {row: j for j, row in enumerate(sel)}
            with torch.inference_mode():
                logits = self.runner.streamer.chunked_lm_head(hidden[torch.tensor(sel, dtype=torch.long, device=dev)])
            for it in items:
                row = sample_rows.get(it.seq.seq_id)
                if row is not None:
                    j = pos[row]
                    new_tokens[it.seq.seq_id] = [sample(probs(logits[j:j + 1], it.seq.params)[0], it.seq)]
            del logits
        del hidden

        if self.draft is not None:  # the draft sees every token the target sees, from wherever it is behind
            draft_batch = [BatchItem(it.seq.token_ids[it.seq.draft_num_computed:it.seq.num_computed + it.num_tokens],
                                     it.seq.draft_num_computed, it.seq.block_table) for it in items]
            self.draft.forward(draft_batch, [])
        for it in items:
            it.seq.num_computed += it.num_tokens
            if self.draft is not None:
                it.seq.draft_num_computed = it.seq.num_computed

    def _run_spec(self, items: list[ScheduledSeq], new_tokens: dict) -> None:
        """Speculative decoding for decoding sequences: draft proposes k tokens one at a time (batched over
        sequences), the target scores all of them in a single forward, rejection sampling decides."""
        seqs = [it.seq for it in items]
        ks = {it.seq.seq_id: it.num_spec for it in items}
        drafts = {s.seq_id: [] for s in seqs}
        q_rows = {s.seq_id: [] for s in seqs}

        # draft step 1: catch up on the committed tokens it has not seen (1-2 tokens), propose d1
        batch = [BatchItem(s.token_ids[s.draft_num_computed:], s.draft_num_computed, s.block_table) for s in seqs]
        rows, off = [], 0
        for b in batch:
            off += len(b.token_ids)
            rows.append(off - 1)
        logits = self.draft.forward(batch, rows)
        for i, s in enumerate(seqs):
            q = probs(logits[i:i + 1], s.params)[0]
            drafts[s.seq_id].append(sample(q, s))
            q_rows[s.seq_id].append(q)
            s.draft_num_computed = len(s.token_ids)
        # draft steps 2..k: feed the previous draft token, propose the next
        for j in range(1, max(ks.values())):
            active = [s for s in seqs if ks[s.seq_id] > j]
            if not active:
                break
            batch = [BatchItem([drafts[s.seq_id][-1]], len(s.token_ids) + j - 1, s.block_table) for s in active]
            logits = self.draft.forward(batch, list(range(len(active))))
            for i, s in enumerate(active):
                q = probs(logits[i:i + 1], s.params)[0]
                drafts[s.seq_id].append(sample(q, s))
                q_rows[s.seq_id].append(q)

        # target verify: the uncomputed committed token(s) + all drafts, logits at the last k + 1 positions
        batch, rows, off = [], [], 0
        for s in seqs:
            toks = s.token_ids[s.num_computed:] + drafts[s.seq_id]
            batch.append(BatchItem(toks, s.num_computed, s.block_table))
            k = ks[s.seq_id]
            rows += range(off + len(toks) - k - 1, off + len(toks))
            off += len(toks)
        logits = self.runner.forward(batch, rows)

        r = 0
        for s in seqs:
            k = ks[s.seq_id]
            p = probs(logits[r:r + k + 1], s.params)
            r += k + 1
            out = rejection_sample(drafts[s.seq_id], torch.stack(q_rows[s.seq_id]), p, s)
            n_acc = len(out) - 1
            old_len = len(s.token_ids)
            s.num_computed = old_len + n_acc  # K/V valid through the accepted drafts
            s.draft_num_computed = min(old_len + k - 1, old_len + n_acc)
            new_tokens[s.seq_id] = out
            self.stats["spec_steps"] += 1
            self.stats["spec_proposed"] += k
            self.stats["spec_accepted"] += n_acc

    def _postprocess(self, scheduled: list[ScheduledSeq], new_tokens: dict) -> list[StepOutput]:
        now = time.perf_counter()
        outputs = []
        for it in scheduled:
            seq = it.seq
            appended = []
            for tok in new_tokens.get(seq.seq_id, []):
                seq.token_ids.append(tok)
                appended.append(tok)
                if seq.first_token_time is None:
                    seq.first_token_time = now
                if tok in seq.params.stop_token_ids:
                    seq.finish_reason = "stop"
                elif seq.num_output >= seq.params.max_tokens or len(seq.token_ids) >= self.max_model_len:
                    seq.finish_reason = "length"
                if seq.finish_reason:
                    break
            if seq.params.max_tokens == 0 and seq.num_computed >= seq.prompt_len:
                seq.finish_reason = "scored"
            self.stats["output_tokens"] += len(appended)

            valid = seq.num_computed if self.draft is None else min(seq.num_computed, seq.draft_num_computed)
            self.block_manager.register_full_blocks(seq, valid)  # before freeing, so finished prompts stay cached
            if seq.finish_reason:
                seq.status = SeqStatus.FINISHED
                seq.finish_time = now
                self.scheduler.finish(seq)
            if appended or seq.finish_reason:
                outputs.append(StepOutput(seq.seq_id, appended, seq.finish_reason is not None, seq.finish_reason))
        return outputs

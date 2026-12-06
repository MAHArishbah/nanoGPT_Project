# inference/ — a vLLM-style engine for the models in model.py

Serves any checkpoint from `train.py` (GPT-2 or LLaMA-style blocks, dense or MoE) with paged
attention, continuous batching, chunked prefill, prefix caching and speculative decoding.
`model.py` is not modified: the engine reuses the trained modules' weights and replaces only the
parts that assume one `(B, T)` batch with a shared position.

```python
from inference.config import EngineConfig, SamplingParams
from inference.engine import LLMEngine

engine = LLMEngine(model, EngineConfig(block_size=16, kv_cache_gb=4), draft_model=None)
outs = engine.generate(list_of_prompt_ids, SamplingParams(max_tokens=64, temperature=0.8, top_k=50))

rid = engine.add_request(prompt_ids, SamplingParams(max_tokens=64))   # streaming
while engine.has_unfinished():
    for out in engine.step():
        print(out.request_id, out.new_token_ids)
```

## Files, in build order

| phase | what | where |
|---|---|---|
| 0 | benchmark harness: TTFT, TPOT, throughput vs `GPT.generate`; greedy-equality check | `benchmark.py` |
| 1 | packed (varlen) forward with per-token positions | `model_runner.py` (`_prepare`, `forward`) |
| 2 | paged KV cache: block pool, block tables, slot mapping; gather-based attention | `block_manager.py`, `attention.py` |
| 3 | continuous batching: requests join/leave every step; preemption when the pool is full | `scheduler.py`, `engine.py` |
| 4 | chunked prefill: one token budget per step shared by prefill chunks and decodes | `scheduler.py` |
| 5 | prefix caching: chain-hashed full blocks, refcounts, LRU eviction; prompt scoring | `block_manager.py`, `hellaswag_prefix.py` |
| 6 | speculative decoding: draft proposes k, target verifies in one pass, rejection sampling | `engine.py` (`_run_spec`), `sampler.py` |

Phase 1's "contiguous KV per sequence" is the special case of phase 2 with one block per sequence,
so only the paged version is kept.

## How a step works

1. **Schedule** (`scheduler.py`). Token budget `max_num_batched_tokens`. Running sequences first:
   a decoder takes 1 token (+ k drafts), a sequence still in prefill takes the next chunk of its
   prompt. Then waiting requests are admitted (prefix-cache lookup first). If the KV pool is full,
   the newest running sequence is preempted (freed, re-queued, recomputed later).
2. **Forward** (`model_runner.py`). Every scheduled token of every sequence goes into one packed
   `(T, C)` batch with its own position. Each layer writes the new K/V into the cache at
   `slot = block_table[pos // bs] * bs + pos % bs`, then attends over the sequence's blocks.
3. **Sample** (`sampler.py`) where a sequence has computed all its tokens; collect prompt logprobs.
4. **Postprocess** (`engine.py`). Append tokens, check stop/length, publish newly full blocks to the
   prefix cache, free finished sequences.

## Invariants worth knowing

- `seq.num_computed` = tokens whose K/V are in the cache. Decoding: exactly one uncomputed token.
- Only full blocks are shared, and writes always go to a sequence's own last block, so shared
  blocks are never written (no copy-on-write).
- At least the last prompt token is always computed (its logits give the first output), and with
  prompt scoring, the token before the first scored one.
- Speculative decoding: after verification, target K/V is valid through the accepted drafts
  (`num_computed = old_len + accepted`); rejected positions are simply overwritten later. The draft
  keeps its own K/V cache under the same block tables, and a block is published only once *both*
  models have computed it.
- MoE models run dropless at inference, so a token's output never depends on its batch.

## Verifying

```
python -m pytest unitTests/test_inference.py          # 22 tests, ~15 s on CPU
python -m inference.benchmark --random-model --device cpu
python -m inference.benchmark --ckpt "out/Modern arch/best.pt" --device cpu --num-prompts 8 --max-tokens 32
python -m inference.benchmark --ckpt target.pt --draft-ckpt draft.pt --spec-tokens 4 --skip-baseline
python -m inference.hellaswag_prefix --ckpt "out/Modern arch/best.pt" --limit 40 --device cpu
```

The tests compare every feature against `GPT.generate` greedily, token for token, on GPT-2,
LLaMA-style and MoE models. Their tiny models are initialised so that greedy decoding has clear
margins and different models genuinely disagree (see `make_model`). Mutating the attention mask, the
prefix hash or the speculative K/V bookkeeping makes them fail.

## Not done yet

- Fast attention kernels (FlexAttention or flash-attn's paged kernel) and CUDA graphs for decode;
  the gather-based attention is exact but copies each sequence's K/V every layer.
- Speed-up from speculative decoding needs a draft much smaller than the target, on a GPU.

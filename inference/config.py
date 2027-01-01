"""Settings of the engine (EngineConfig) and of one request (SamplingParams)."""

from dataclasses import dataclass


@dataclass
class EngineConfig:
    """How the engine batches requests and lays out the KV cache."""

    block_size: int = 16  # tokens per KV-cache block (page)
    num_blocks: int = 0  # KV-cache blocks in the pool; 0: from kv_cache_gb, else max_num_seqs full-length sequences
    kv_cache_gb: float = 0.0  # memory for the KV pool (target + draft), used when num_blocks is 0
    max_num_seqs: int = 64  # most sequences running at once (the decode batch size limit)
    max_num_batched_tokens: int = 2048  # per-step token budget, shared by prefill chunks and decode tokens
    enable_chunked_prefill: bool = True  # split long prompts across steps so decodes are never stalled
    enable_prefix_caching: bool = True  # reuse the KV of identical full prompt blocks across requests
    num_spec_tokens: int = 0  # speculative decoding: draft tokens proposed per step (needs a draft model)
    loop_r: int = 0  # looped models only: recurrence steps; 0 -> model.config.loop_r_infer
    # Memory-optimisation knobs (all lossless, CPU + CUDA portable)
    max_resident_free_blocks: int = 128  # max freed protected (reused) KV blocks kept resident in RAM/VRAM
    max_probation_blocks: int = -1  # max freed never-hit KV blocks kept resident; -1: auto (max_model_len // block_size)
    kv_slab_blocks: int = 32  # blocks per dynamic KV slab (allocated on demand, freed when empty)
    weight_streaming: str = "auto"  # 'auto' ('idle' on CPU clean file-backed mmap, 'off' elsewhere), 'layer', 'idle', or 'off'


@dataclass
class SamplingParams:
    """What one request wants generated."""

    max_tokens: int = 64  # new tokens to generate; 0: only score the prompt (see prompt_logprobs_from)
    temperature: float = 1.0  # 0: greedy (argmax)
    top_k: int | None = None  # sample only among the top_k most likely tokens
    stop_token_ids: tuple = ()  # finish when one of these is generated, e.g. (50256,) for <|endoftext|>
    seed: int | None = None  # per-request random seed, for reproducible sampling
    prompt_logprobs_from: int | None = None  # also return log p(prompt[i] | prompt[:i]) for i >= this index

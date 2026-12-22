"""Tests for the inference engine (inference/): every feature must reproduce GPT.generate's greedy output."""

import math

import pytest
import torch
import torch.nn.functional as F

from inference.block_manager import BlockManager
from inference.config import EngineConfig, SamplingParams
from inference.engine import LLMEngine
from inference.sampler import rejection_sample
from inference.sequence import Sequence
from model import GPT, ExpertLinear, GPTConfig

VOCAB = 97
CTX = 64
ARCHS = {
    "gpt2": dict(norm="layernorm", mlp="gelu", pos_emb="learned"),
    "llama": dict(norm="rmsnorm", mlp="swiglu", pos_emb="rope"),
    "moe": dict(norm="rmsnorm", mlp="moe", pos_emb="rope", n_expert=4, n_expert_active=2),
}
GREEDY = SamplingParams(max_tokens=12, temperature=0)


def make_model(arch="llama", seed=0, **kw):
    """A tiny random model whose greedy output is a real test.

    With GPT-2's init (std 0.02) every logit is nearly equal, so float rounding could flip greedy ties.
    Raising only the (tied) embedding makes the model just copy its input token, so any two models
    agree and attention barely matters. So: matmul weights at std 1.5/sqrt(fan_in) (the blocks shape
    the output) and embeddings at std 0.5 (top-1/top-2 logit gaps >= ~0.002, far above rounding)."""
    torch.manual_seed(seed)
    model = GPT(GPTConfig(block_size=CTX, vocab_size=VOCAB, n_layer=2, n_head=2, n_embd=32, **{**ARCHS[arch], **kw}))
    for m in model.modules():
        if isinstance(m, torch.nn.Linear) and m is not model.lm_head:
            torch.nn.init.normal_(m.weight, std=1.5 / math.sqrt(m.weight.shape[1]))
        elif isinstance(m, ExpertLinear):  # weight is (experts, in, out)
            torch.nn.init.normal_(m.weight, std=1.5 / math.sqrt(m.weight.shape[1]))
    torch.nn.init.normal_(model.lm_head.weight, std=0.5)
    if model.transformer.wpe is not None:
        torch.nn.init.normal_(model.transformer.wpe.weight, std=0.5)
    return model.eval()


def prompts(n, lengths=(3, 9, 17, 30), seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (lengths[i % len(lengths)],), generator=g).tolist() for i in range(n)]


def reference(model, prompt, max_new):
    """GPT.generate's greedy continuation (top_k=1)."""
    idx = torch.tensor([prompt])
    return model.generate(idx, max_new, top_k=1)[0, len(prompt):].tolist()


# ---------------------------------------------------------------- block manager


def test_block_manager_prefix_hits_refcounts_and_lru_eviction():
    bm = BlockManager(num_blocks=6, block_size=4)
    a = Sequence(0, list(range(10)), SamplingParams(), 0.0)
    assert bm.allocate_prefix(a, 9) == 0  # empty cache
    assert bm.ensure_capacity(a, 10) and len(a.block_table) == 3 and bm.num_free_blocks == 3
    bm.register_full_blocks(a, 10)  # blocks 0 and 1 are full -> cached
    assert len(bm.cached) == 2

    b = Sequence(1, list(range(8)) + [99, 98], SamplingParams(), 0.0)  # shares the first 2 blocks
    assert bm.allocate_prefix(b, 9) == 8
    assert b.block_table == a.block_table[:2] and bm.ref_count[a.block_table[0]] == 2

    bm.free(a)
    bm.free(b)
    assert bm.num_free_blocks == 6 and len(bm.cached) == 2  # content stays findable after free
    c = Sequence(2, list(range(8)) + [5], SamplingParams(), 0.0)
    assert bm.allocate_prefix(c, 8) == 8  # still a hit
    bm.free(c)
    # allocating every block evicts the cached ones too
    d = Sequence(3, [7] * 24, SamplingParams(), 0.0)
    assert bm.ensure_capacity(d, 24) and not bm.cached
    assert not bm.ensure_capacity(Sequence(4, [1], SamplingParams(), 0.0), 1)  # pool exhausted


def test_block_manager_ignores_hash_matches_with_different_tokens():
    bm = BlockManager(num_blocks=4, block_size=2)
    a = Sequence(0, [1, 2, 3], SamplingParams(), 0.0)
    bm.ensure_capacity(a, 3)
    bm.register_full_blocks(a, 3)
    h = next(iter(bm.cached))
    bm.block_tokens[bm.cached[h]] = (9, 9)  # simulate a collision: same hash, other tokens
    b = Sequence(1, [1, 2, 3], SamplingParams(), 0.0)
    assert bm.allocate_prefix(b, 2) == 0


# ---------------------------------------------------------------- greedy equality with GPT.generate


@pytest.mark.parametrize("arch", list(ARCHS))
def test_engine_matches_generate(arch):
    model = make_model(arch)
    ps = prompts(6)
    outs = LLMEngine(model, EngineConfig(block_size=4)).generate(ps, GREEDY)
    for p, o in zip(ps, outs):
        assert o.output_ids == reference(model, p, GREEDY.max_tokens)
        assert o.finish_reason == "length"


@pytest.mark.parametrize("cfg", [
    dict(block_size=1),  # every token its own page
    dict(block_size=16, max_num_batched_tokens=5),  # prompts split into many chunks, mixed with decodes
    dict(block_size=4, max_num_seqs=2),  # continuous batching: requests join as others finish
    dict(block_size=4, num_blocks=17, max_num_batched_tokens=64),  # a tiny pool: forces preemption
    dict(block_size=8, enable_chunked_prefill=False, max_num_batched_tokens=CTX),
], ids=["bs1", "chunked", "slots", "preempt", "no-chunk"])
def test_engine_features_keep_greedy_output(cfg):
    model = make_model("moe")
    ps = prompts(8)
    engine = LLMEngine(model, EngineConfig(enable_prefix_caching=False, **cfg))
    outs = engine.generate(ps, GREEDY)
    for p, o in zip(ps, outs):
        assert o.output_ids == reference(model, p, GREEDY.max_tokens)
    if "num_blocks" in cfg:
        assert engine.scheduler.num_preemptions > 0
    assert engine.block_manager.num_free_blocks == engine.block_manager.num_blocks  # nothing leaked


def test_prefix_caching_reuses_blocks_and_keeps_output():
    model = make_model("llama")
    shared = prompts(1, lengths=(20,), seed=5)[0]
    ps = [shared + [i] for i in range(5)]
    engine = LLMEngine(model, EngineConfig(block_size=4, enable_prefix_caching=True))
    first = engine.generate(ps[:1], GREEDY)  # warms the cache
    rest = engine.generate(ps[1:], GREEDY)
    assert all(o.num_cached_tokens == 20 for o in rest)  # 5 full blocks of the shared prefix
    for p, o in zip(ps, first + rest):
        assert o.output_ids == reference(model, p, GREEDY.max_tokens)


def test_stop_tokens_and_max_model_len():
    model = make_model("gpt2")
    p = prompts(1, lengths=(10,))[0]
    ref = reference(model, p, 12)
    stop = ref[3]
    out = LLMEngine(model).generate([p], SamplingParams(max_tokens=12, temperature=0, stop_token_ids=(stop,)))[0]
    assert out.output_ids == ref[:ref.index(stop) + 1] and out.finish_reason == "stop"
    long = prompts(1, lengths=(CTX - 3,))[0]
    out = LLMEngine(model).generate([long], SamplingParams(max_tokens=50, temperature=0))[0]
    assert len(out.output_ids) == 3 and out.finish_reason == "length"


# ---------------------------------------------------------------- prompt logprobs (scoring)


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_prompt_logprobs_match_a_full_forward(prefix_caching):
    model = make_model("moe")
    ctx_tokens = prompts(1, lengths=(13,), seed=7)[0]
    endings = [prompts(1, lengths=(n,), seed=s)[0] for n, s in ((4, 8), (6, 9), (5, 10))]
    engine = LLMEngine(model, EngineConfig(block_size=4, enable_prefix_caching=prefix_caching))
    params = SamplingParams(max_tokens=0, prompt_logprobs_from=len(ctx_tokens))
    outs = engine.generate([ctx_tokens + endings[0]], params) + engine.generate([ctx_tokens + e for e in endings[1:]], params)
    for e, o in zip(endings, outs):
        toks = torch.tensor([ctx_tokens + e])
        with torch.no_grad():
            logits, _ = model(toks, targets=toks)
        logp = torch.log_softmax(logits[0].float(), -1)
        expected = [float(logp[p - 1, toks[0, p]]) for p in range(len(ctx_tokens), toks.size(1))]
        assert o.prompt_logprobs == pytest.approx(expected, abs=1e-4)
        assert o.finish_reason == "scored" and o.output_ids == []
    if prefix_caching:
        assert all(o.num_cached_tokens == 12 for o in outs[1:])  # 3 full blocks, capped before token 13


# ---------------------------------------------------------------- speculative decoding


@pytest.mark.parametrize("draft_seed", [0, 3], ids=["draft=target", "other-draft"])
@pytest.mark.parametrize("k", [1, 4])
def test_speculative_greedy_matches_target(draft_seed, k):
    target = make_model("moe")
    draft = make_model("gpt2", seed=draft_seed) if draft_seed else make_model("moe")
    ps = prompts(6)
    engine = LLMEngine(target, EngineConfig(block_size=4, num_spec_tokens=k), draft_model=draft)
    outs = engine.generate(ps, GREEDY)
    for p, o in zip(ps, outs):
        assert o.output_ids == reference(target, p, GREEDY.max_tokens)
    s = engine.stats
    assert s["spec_steps"] > 0
    if draft_seed == 0:
        assert s["spec_accepted"] == s["spec_proposed"]  # identical draft: every token accepted
    else:
        assert s["spec_accepted"] < s["spec_proposed"]  # a different model disagrees, so rejections happen
    assert engine.block_manager.num_free_blocks == engine.block_manager.num_blocks


def test_speculative_with_chunks_preemption_and_prefix_cache():
    target, draft = make_model("llama"), make_model("llama", seed=4)
    ps = prompts(8)
    cfg = EngineConfig(block_size=4, num_blocks=24, max_num_batched_tokens=10, num_spec_tokens=3)
    engine = LLMEngine(target, cfg, draft_model=draft)
    for p, o in zip(ps, engine.generate(ps, GREEDY)):
        assert o.output_ids == reference(target, p, GREEDY.max_tokens)


def test_rejection_sampling_reproduces_the_target_distribution():
    """Whatever the draft proposes, accepted/replaced tokens are distributed as p."""
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(2, 6) * 2, -1)
    q = torch.softmax(torch.randn(1, 6) * 2, -1)
    seq = Sequence(0, [0], SamplingParams(temperature=1.0, seed=123), 0.0)
    counts = torch.zeros(6)
    n = 20000
    for _ in range(n):
        d = int(torch.multinomial(q[0], 1))
        counts[rejection_sample([d], q, p, seq)[0]] += 1
    assert torch.allclose(counts / n, p[0], atol=0.015)


def test_kv_cache_gb_sizes_the_pool():
    from inference.engine import kv_bytes_per_block
    model = make_model("llama")
    per_block = kv_bytes_per_block(model, 4)  # 2 (k, v) * 2 layers * 4 tokens * 32 dims * 4 bytes
    assert per_block == 2 * 2 * 4 * 32 * 4
    engine = LLMEngine(model, EngineConfig(block_size=4, kv_cache_gb=100 * per_block / 1e9))
    assert engine.block_manager.num_blocks == 100
    assert engine.runner.kv_cache_bytes() == 100 * per_block


def test_seeded_sampling_is_reproducible():
    model = make_model("llama")
    ps = prompts(3)
    params = [SamplingParams(max_tokens=10, temperature=0.8, top_k=20, seed=s) for s in (1, 2, 3)]
    a = LLMEngine(model).generate(ps, params)
    b = LLMEngine(model, EngineConfig(block_size=1, max_num_batched_tokens=7)).generate(ps, params)
    assert [o.output_ids for o in a] == [o.output_ids for o in b]


def test_abort_frees_blocks_and_leaves_other_requests_unchanged():
    model = make_model("moe")
    ps = prompts(4)
    engine = LLMEngine(model, EngineConfig(block_size=4))
    rids = [engine.add_request(p, GREEDY) for p in ps]
    for _ in range(3):
        engine.step()
    assert engine.abort_request(rids[1]) and not engine.abort_request(rids[1])  # second abort: already finished
    assert engine.release(rids[1]).finish_reason == "abort"
    while engine.has_unfinished():
        engine.step()
    for i in (0, 2, 3):
        assert engine.release(rids[i]).output_ids == reference(model, ps[i], GREEDY.max_tokens)
    assert engine.block_manager.num_free_blocks == engine.block_manager.num_blocks and not engine.seqs
    waiting = engine.add_request(ps[0], GREEDY)  # aborting a request that never ran
    assert engine.abort_request(waiting) and not engine.has_unfinished()


# ---------------------------------------------------------------- QK-Norm, Value Residual & MoE shared expert parity


def _init_non_trivial_attn_extras(model):
    """Give QK-Norm gains and Value Residual v_lambda non-default values so parity tests catch any wiring bug."""
    with torch.no_grad():
        for i, block in enumerate(model.transformer.h):
            if model.config.qk_norm:
                block.attn.q_norm.weight.normal_(mean=1.0, std=0.3)
                block.attn.k_norm.weight.normal_(mean=1.0, std=0.3)
            if model.config.value_residual and i > 0:
                block.attn.v_lambda.fill_(0.25 if i % 2 else 0.75)


@pytest.mark.parametrize(
    "extra",
    [
        dict(qk_norm=True, value_residual=False),
        dict(qk_norm=False, value_residual=True),
        dict(qk_norm=True, value_residual=True),
    ],
    ids=["qk_norm", "value_residual", "qk_norm+value_residual"],
)
def test_engine_parity_qk_norm_and_value_residual(extra):
    """ModelRunner logits and LLMEngine greedy outputs match GPT.forward / GPT.generate with QK-Norm and/or VRes."""
    model = make_model("llama", **extra)
    _init_non_trivial_attn_extras(model)
    ps = prompts(6)

    # direct logits parity: ModelRunner.forward vs GPT.forward
    from inference.model_runner import BatchItem, ModelRunner
    runner = ModelRunner(model, num_blocks=16, block_size=4)
    p = ps[2]
    n_blocks = (len(p) + 3) // 4
    runner_logits = runner.forward([BatchItem(p, 0, list(range(n_blocks)))], list(range(len(p))))
    with torch.no_grad():
        idx = torch.tensor([p])
        ref_logits, _ = model(idx, targets=idx)
    torch.testing.assert_close(runner_logits, ref_logits[0].float(), atol=1e-4, rtol=1e-4)

    # greedy generation parity (including chunked prefill and prefix caching)
    engine = LLMEngine(model, EngineConfig(block_size=4, max_num_batched_tokens=7, enable_prefix_caching=True))
    outs = engine.generate(ps, GREEDY)
    for pr, o in zip(ps, outs):
        assert o.output_ids == reference(model, pr, GREEDY.max_tokens)


@pytest.mark.parametrize("with_attn_extras", [False, True], ids=["moe+shared", "moe+shared+qk+vres"])
def test_engine_parity_moe_shared_expert(with_attn_extras):
    """MoE with a shared expert (with and without QK-Norm + Value Residual) matches GPT.forward and GPT.generate."""
    extra = dict(moe_shared_experts=1)
    if with_attn_extras:
        extra.update(qk_norm=True, value_residual=True)
    model = make_model("moe", **extra)
    _init_non_trivial_attn_extras(model)
    ps = prompts(6)

    # direct logits parity
    from inference.model_runner import BatchItem, ModelRunner
    runner = ModelRunner(model, num_blocks=16, block_size=4)
    p = ps[3]
    n_blocks = (len(p) + 3) // 4
    runner_logits = runner.forward([BatchItem(p, 0, list(range(n_blocks)))], list(range(len(p))))
    with torch.no_grad():
        idx = torch.tensor([p])
        ref_logits, _ = model(idx, targets=idx)
    torch.testing.assert_close(runner_logits, ref_logits[0].float(), atol=1e-4, rtol=1e-4)

    # greedy generation parity
    engine = LLMEngine(model, EngineConfig(block_size=4, enable_prefix_caching=True))
    for pr, o in zip(ps, engine.generate(ps, GREEDY)):
        assert o.output_ids == reference(model, pr, GREEDY.max_tokens)


@pytest.mark.parametrize("moe_router", ["softmax", "sigmoid"])
def test_engine_parity_moe_aux_free_with_nonzero_expert_bias(moe_router):
    """With moe_balance='aux_free' (softmax or sigmoid router) and non-zero expert_bias,
    ModelRunner and LLMEngine match GPT.forward / generate."""
    model = make_model(
        "moe", moe_shared_experts=1, moe_balance="aux_free", moe_router=moe_router,
        qk_norm=True, value_residual=True,
    )
    _init_non_trivial_attn_extras(model)
    with torch.no_grad():
        model.transformer.h[0].mlp.expert_bias.copy_(torch.tensor([0.5, -0.4, 0.2, -0.3]))
        model.transformer.h[1].mlp.expert_bias.copy_(torch.tensor([-0.6, 0.7, -0.1, 0.0]))
    before = [b.mlp.expert_bias.clone() for b in model.transformer.h]
    ps = prompts(6)

    from inference.model_runner import BatchItem, ModelRunner
    runner = ModelRunner(model, num_blocks=16, block_size=4)
    p = ps[2]
    n_blocks = (len(p) + 3) // 4
    runner_logits = runner.forward([BatchItem(p, 0, list(range(n_blocks)))], list(range(len(p))))
    with torch.no_grad():
        idx = torch.tensor([p])
        ref_logits, _ = model(idx, targets=idx)
    torch.testing.assert_close(runner_logits, ref_logits[0].float(), atol=1e-4, rtol=1e-4)

    engine = LLMEngine(model, EngineConfig(block_size=4, enable_prefix_caching=True))
    for pr, o in zip(ps, engine.generate(ps, GREEDY)):
        assert o.output_ids == reference(model, pr, GREEDY.max_tokens)
    # inference never modifies expert_bias
    for b, ref in zip(model.transformer.h, before):
        assert torch.equal(b.mlp.expert_bias, ref)


def test_engine_parity_looped_moe_prefill_decode_prefix_cache_and_kv_sizing():
    """For loop='add' MoE at r=2 (and custom loop_r=3): ModelRunner logits match GPT.forward, LLMEngine
    greedy generation matches GPT.generate across chunked prefill + decode + prefix cache hits, and
    kv_bytes_per_block / k_cache shape use model.num_kv_layers(r)."""
    from inference.engine import kv_bytes_per_block
    from inference.model_runner import BatchItem, ModelRunner

    torch.manual_seed(0)
    model = GPT(GPTConfig(
        block_size=CTX, vocab_size=VOCAB, n_layer=4, n_head=2, n_embd=32,
        **ARCHS["moe"], moe_shared_experts=1, moe_balance="aux_free", moe_router="sigmoid",
        qk_norm=True, value_residual=True,
        loop="add", loop_prelude=1, loop_recur=2, loop_coda=1, loop_r_infer=2,
    )).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("wte.weight", "wpe.weight")):
                p.normal_(std=0.5)
            elif p.ndim >= 2:
                p.normal_(std=1.5 / (p.shape[-1] ** 0.5))
    _init_non_trivial_attn_extras(model)
    with torch.no_grad():
        model.transformer.inj_norm.weight.normal_(mean=1.0, std=0.25)
        for i, b in enumerate(model.transformer.h):
            b.mlp.expert_bias.copy_(torch.tensor([0.4, -0.3, 0.2, -0.1]) * (i + 1))

    # kv_bytes_per_block and k_cache first dim follow num_kv_layers(r)
    assert model.num_kv_layers() == 6
    assert model.num_kv_layers(3) == 8
    elem = next(model.parameters()).element_size()
    assert kv_bytes_per_block(model, 4) == 2 * 6 * 4 * model.config.n_embd * elem
    assert kv_bytes_per_block(model, 4, loop_r=3) == 2 * 8 * 4 * model.config.n_embd * elem

    runner = ModelRunner(model, num_blocks=16, block_size=4)
    assert runner.k_cache.shape[0] == 6 and runner.v_cache.shape[0] == 6
    runner_r3 = ModelRunner(model, num_blocks=16, block_size=4, loop_r=3)
    assert runner_r3.k_cache.shape[0] == 8

    # direct prefill logits parity at r=2 and r=3
    ps = prompts(6)
    p = ps[2]
    n_blocks = (len(p) + 3) // 4
    logits_r2 = runner.forward([BatchItem(p, 0, list(range(n_blocks)))], list(range(len(p))))
    logits_r3 = runner_r3.forward([BatchItem(p, 0, list(range(n_blocks)))], list(range(len(p))))
    with torch.no_grad():
        idx = torch.tensor([p])
        ref_r2, _ = model(idx, targets=idx)
        ref_r3, _ = model(idx, targets=idx, loop_r=3)
    torch.testing.assert_close(logits_r2, ref_r2[0].float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(logits_r3, ref_r3[0].float(), atol=1e-4, rtol=1e-4)

    # chunked prefill + decode + prefix-cache hits (first request populates prefix cache, rest hit it)
    shared_prefix = ps[2][:8]
    prefixed = [shared_prefix + [10 + i, 20 + i, 30 + i] for i in range(4)] + ps[:2]
    engine = LLMEngine(model, EngineConfig(block_size=4, max_num_batched_tokens=7, enable_prefix_caching=True))
    assert engine.runner.k_cache.shape[0] == 6
    first_out = engine.generate([prefixed[0]], GREEDY)[0]
    rest_outs = engine.generate(prefixed[1:], GREEDY)
    outs = [first_out] + rest_outs
    for pr, o in zip(prefixed, outs):
        assert o.output_ids == reference(model, pr, GREEDY.max_tokens)
    # verify prefix caching actually hit on the shared-prefix requests
    assert all(o.num_cached_tokens == 8 for o in rest_outs[:3])


@pytest.mark.parametrize("looped", [False, True], ids=["plain", "looped"])
def test_engine_parity_moe_dense_layer0_and_router_center(looped):
    """ModelRunner logits and LLMEngine greedy generation match GPT.forward / GPT.generate
    with moe_dense_layers=1 + moe_router_center=True, both non-looped and looped."""
    from inference.model_runner import BatchItem, ModelRunner

    torch.manual_seed(0)
    extra = (
        dict(n_layer=5, loop="add", loop_prelude=2, loop_recur=2, loop_coda=1, loop_r_infer=2)
        if looped else dict(n_layer=4, loop="none")
    )
    model = GPT(GPTConfig(
        block_size=CTX, vocab_size=VOCAB, n_head=2, n_embd=32,
        **ARCHS["moe"], moe_shared_experts=1, moe_balance="aux_free", moe_router="sigmoid",
        moe_dense_layers=1, moe_router_center=True, qk_norm=True, value_residual=True,
        **extra,
    )).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("wte.weight", "wpe.weight")):
                p.normal_(std=0.5)
            elif p.ndim >= 2:
                p.normal_(std=1.5 / (p.shape[-1] ** 0.5))
    _init_non_trivial_attn_extras(model)
    with torch.no_grad():
        if looped:
            model.transformer.inj_norm.weight.normal_(mean=1.0, std=0.2)
        for i, b in enumerate(model.transformer.h):
            if b.is_moe:
                b.mlp.expert_bias.copy_(torch.tensor([0.2, -0.15, 0.1, -0.15]) * i)

    ps = prompts(6)
    p = ps[2]
    n_blocks = (len(p) + 3) // 4
    runner = ModelRunner(model, num_blocks=16, block_size=4)
    runner_logits = runner.forward([BatchItem(p, 0, list(range(n_blocks)))], list(range(len(p))))
    with torch.no_grad():
        idx = torch.tensor([p])
        ref_logits, _ = model(idx, targets=idx)
    torch.testing.assert_close(runner_logits, ref_logits[0].float(), atol=1e-4, rtol=1e-4)

    engine = LLMEngine(model, EngineConfig(block_size=4, max_num_batched_tokens=7, enable_prefix_caching=True))
    for pr, o in zip(ps, engine.generate(ps, GREEDY)):
        assert o.output_ids == reference(model, pr, GREEDY.max_tokens)

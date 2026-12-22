"""Unit tests for model.py: the building blocks, the GPT model, the KV cache and generation."""

import math
from dataclasses import asdict

import pytest
import torch
from torch.nn import functional as F

from model import (
    GPT,
    MLP,
    Block,
    CausalSelfAttention,
    GPTConfig,
    KVCache,
    LayerNorm,
    RMSNorm,
    SwiGLUMLP,
    apply_rope,
    make_mlp,
    make_norm,
    rope_cos_sin,
)

VOCAB = 64

# the two architectures train.py is used with
ARCHS = {
    "gpt2": dict(norm="layernorm", mlp="gelu", pos_emb="learned"),
    "modern": dict(norm="rmsnorm", mlp="swiglu", pos_emb="rope"),
}


def tiny_config(**overrides):
    """A GPTConfig small enough to run on a CPU in milliseconds."""
    args = dict(block_size=16, vocab_size=VOCAB, n_layer=2, n_head=2, n_embd=32, dropout=0.0, bias=True)
    args.update(overrides)
    return GPTConfig(**args)


def use_manual_attention(module):
    """Switch every attention layer inside module to the non-flash path (the PyTorch < 2.0 one)."""
    for m in module.modules():
        if isinstance(m, CausalSelfAttention):
            bs = 16
            m.flash = False
            m.register_buffer("bias", torch.tril(torch.ones(bs, bs)).view(1, 1, bs, bs))


@pytest.fixture(params=list(ARCHS))
def arch(request):
    """Run the test once for the GPT-2 architecture and once for the modern one."""
    return ARCHS[request.param]


# ---------------------------------------------------------------- config


def test_default_config_is_gpt2_small():
    """The GPTConfig defaults describe GPT-2 small (124M) with a vocab padded to a multiple of 64."""
    c = GPTConfig()
    assert (c.n_layer, c.n_head, c.n_embd, c.block_size) == (12, 12, 768, 1024)
    assert c.vocab_size >= 50257 and c.vocab_size % 64 == 0
    assert (c.norm, c.mlp, c.pos_emb) == ("layernorm", "gelu", "learned")


# ---------------------------------------------------------------- normalisation


@pytest.mark.parametrize("bias", [True, False])
def test_layernorm_matches_formula(bias):
    """LayerNorm subtracts the mean, divides by the std, then scales (and shifts when bias is on)."""
    ln = LayerNorm(8, bias=bias)
    with torch.no_grad():
        ln.weight.normal_()
        if bias:
            ln.bias.normal_()
    x = torch.randn(3, 5, 8)
    expected = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + 1e-5)
    expected = expected * ln.weight + (ln.bias if bias else 0)
    torch.testing.assert_close(ln(x), expected)


def test_layernorm_without_bias_has_only_a_scale():
    """With bias=False the only learnable parameter is the scale."""
    ln = LayerNorm(8, bias=False)
    assert ln.bias is None
    assert [name for name, _ in ln.named_parameters()] == ["weight"]


def test_rmsnorm_matches_formula():
    """RMSNorm divides by the root-mean-square and scales, with no mean subtraction and no shift."""
    norm = RMSNorm(8)
    with torch.no_grad():
        norm.weight.normal_()
    x = torch.randn(3, 5, 8)
    expected = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * norm.weight
    torch.testing.assert_close(norm(x), expected)
    assert [name for name, _ in norm.named_parameters()] == ["weight"]  # no shift


def test_make_norm_picks_the_configured_layer():
    """make_norm builds the layer config.norm names and rejects unknown names."""
    assert isinstance(make_norm(tiny_config(norm="layernorm")), LayerNorm)
    assert isinstance(make_norm(tiny_config(norm="rmsnorm")), RMSNorm)
    with pytest.raises(ValueError, match="unknown norm"):
        make_norm(tiny_config(norm="batchnorm"))


# ---------------------------------------------------------------- RoPE


def test_rope_tables_shape_and_values():
    """The cos/sin tables have one row per position, start unrotated and turn the first pair 1 rad per step."""
    cos, sin = rope_cos_sin(8, 10)
    assert cos.shape == sin.shape == (10, 8)
    # position 0 is not rotated
    torch.testing.assert_close(cos[0], torch.ones(8))
    torch.testing.assert_close(sin[0], torch.zeros(8))
    torch.testing.assert_close(cos**2 + sin**2, torch.ones(10, 8))
    # dims i and i + hs/2 share an angle
    torch.testing.assert_close(cos[:, :4], cos[:, 4:])
    # the first pair turns fastest: one radian per position
    torch.testing.assert_close(sin[:, 0], torch.sin(torch.arange(10.0)))


def test_rope_needs_an_even_head_size():
    """RoPE rotates pairs of dimensions, so an odd head size is rejected."""
    with pytest.raises(AssertionError):
        rope_cos_sin(7, 10)


def test_apply_rope_is_a_rotation():
    """apply_rope keeps the shape and the vector lengths, and leaves position 0 unchanged."""
    cos, sin = rope_cos_sin(8, 6)
    x = torch.randn(2, 3, 6, 8)
    y = apply_rope(x, cos, sin)
    assert y.shape == x.shape
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))  # rotations keep lengths
    torch.testing.assert_close(y[..., 0, :], x[..., 0, :])  # position 0 is unchanged


def test_apply_rope_scores_depend_only_on_relative_position():
    """After RoPE, q . k depends on how far apart the two tokens are, not on where they sit."""
    T, hs = 10, 8
    cos, sin = rope_cos_sin(hs, T)
    q = torch.randn(hs).expand(1, 1, T, hs)  # the same query at every position
    k = torch.randn(hs).expand(1, 1, T, hs)  # the same key at every position
    scores = apply_rope(q, cos, sin)[0, 0] @ apply_rope(k, cos, sin)[0, 0].T  # (T, T)
    # same distance, same score, wherever the pair sits
    torch.testing.assert_close(scores[3, 1], scores[7, 5])
    torch.testing.assert_close(scores[2, 0], scores[9, 7])
    torch.testing.assert_close(scores[4, 4], scores[0, 0])


def test_apply_rope_keeps_the_input_dtype():
    """float32 tables applied to a bf16 input still give bf16, as needed under autocast."""
    cos, sin = rope_cos_sin(8, 4)  # float32 tables
    x = torch.randn(1, 1, 4, 8, dtype=torch.bfloat16)
    assert apply_rope(x, cos, sin).dtype == torch.bfloat16


# ---------------------------------------------------------------- KV cache


def test_kv_cache_starts_empty():
    """A new cache holds nothing for any layer and starts at position 0."""
    cache = KVCache(3)
    assert cache.k == [None] * 3 and cache.v == [None] * 3 and cache.pos == 0


def test_kv_cache_appends_along_the_time_dimension():
    """update appends new k/v after the cached ones, per layer, without moving pos."""
    cache = KVCache(2)
    k1, v1 = torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4)
    k, v = cache.update(0, k1, v1)
    assert torch.equal(k, k1) and torch.equal(v, v1)

    k2, v2 = torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4)
    k, v = cache.update(0, k2, v2)
    assert k.shape == v.shape == (1, 2, 4, 4)
    assert torch.equal(k[:, :, :3], k1) and torch.equal(k[:, :, 3:], k2)
    assert torch.equal(v[:, :, :3], v1) and torch.equal(v[:, :, 3:], v2)
    assert cache.k[1] is None  # layers are cached separately
    assert cache.pos == 0  # GPT.forward moves pos, not update


# ---------------------------------------------------------------- attention


def test_attention_needs_n_embd_divisible_by_n_head():
    """The embedding must split evenly into heads."""
    with pytest.raises(AssertionError):
        CausalSelfAttention(tiny_config(n_embd=30, n_head=4))


@pytest.mark.parametrize("manual", [False, True])
def test_attention_is_causal(manual):
    """Changing later tokens never changes the outputs at earlier positions, on both attention paths."""
    attn = CausalSelfAttention(tiny_config()).eval()
    if manual:
        use_manual_attention(attn)
    x = torch.randn(2, 8, 32)
    changed = x.clone()
    changed[:, 5:] = torch.randn(2, 3, 32)  # change only the future
    with torch.no_grad():
        y, y_changed = attn(x), attn(changed)
    assert y.shape == x.shape
    torch.testing.assert_close(y[:, :5], y_changed[:, :5])  # the past cannot see the change
    assert not torch.allclose(y[:, 5:], y_changed[:, 5:])


@pytest.mark.parametrize("rope", [False, True])
def test_flash_and_manual_attention_agree(rope):
    """The fused scaled_dot_product_attention kernel and the manual masked softmax give the same output."""
    attn = CausalSelfAttention(tiny_config()).eval()
    x = torch.randn(2, 8, 32)
    tables = rope_cos_sin(16, 8) if rope else None
    with torch.no_grad():
        y_flash = attn(x, tables)
        use_manual_attention(attn)
        y_manual = attn(x, tables)
    torch.testing.assert_close(y_flash, y_manual, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------- MLPs and blocks


@pytest.mark.parametrize("mlp_cls", [MLP, SwiGLUMLP])
def test_mlp_is_position_wise(mlp_cls):
    """Both MLPs keep the shape and transform each position on its own."""
    mlp = mlp_cls(tiny_config()).eval()
    x = torch.randn(2, 6, 32)
    changed = x.clone()
    changed[:, 3] = torch.randn(2, 32)
    y, y_changed = mlp(x), mlp(changed)
    assert y.shape == x.shape
    keep = [0, 1, 2, 4, 5]
    torch.testing.assert_close(y[:, keep], y_changed[:, keep])


def test_swiglu_hidden_size():
    """SwiGLU's hidden size is 8/3 * n_embd rounded up to a multiple of 64, with gate and up fused."""
    mlp = SwiGLUMLP(tiny_config(n_embd=768, n_head=12))
    assert mlp.c_proj.in_features == 2048  # 8 * 768 / 3 = 2048 exactly
    assert mlp.c_fc.out_features == 2 * 2048  # gate and up fused
    # rounded up to a multiple of 64
    assert SwiGLUMLP(tiny_config(n_embd=32)).c_proj.in_features == 128


def test_swiglu_has_as_many_weights_as_gelu_mlp():
    """At n_embd=768 the three SwiGLU matrices hold exactly as many weights as GELU's two."""
    cfg = tiny_config(n_embd=768, n_head=12, bias=False)
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(SwiGLUMLP(cfg)) == count(MLP(cfg))


def test_make_mlp_picks_the_configured_layer():
    """make_mlp builds the MLP config.mlp names and rejects unknown names."""
    assert isinstance(make_mlp(tiny_config(mlp="gelu")), MLP)
    assert isinstance(make_mlp(tiny_config(mlp="swiglu")), SwiGLUMLP)
    with pytest.raises(ValueError, match="unknown mlp"):
        make_mlp(tiny_config(mlp="relu"))


def test_block_keeps_the_shape(arch):
    """A transformer block maps (B, T, C) to (B, T, C) for both architectures."""
    block = Block(tiny_config(**arch))
    x = torch.randn(2, 8, 32)
    rope = rope_cos_sin(16, 8) if arch["pos_emb"] == "rope" else None
    assert block(x, rope).shape == x.shape


# ---------------------------------------------------------------- GPT: construction


def test_unknown_pos_emb_is_rejected():
    """GPT only accepts 'learned' or 'rope' positions."""
    with pytest.raises(ValueError, match="unknown pos_emb"):
        GPT(tiny_config(pos_emb="sinusoidal"))


def test_embedding_and_lm_head_share_weights(arch):
    """The token embedding and the LM head are one tied matrix."""
    model = GPT(tiny_config(**arch))
    assert model.lm_head.weight is model.transformer.wte.weight


def test_learned_positions_have_a_table_and_rope_does_not():
    """Learned positions use a wpe table; RoPE has none and keeps its cos/sin tables out of the state dict."""
    learned = GPT(tiny_config(**ARCHS["gpt2"]))
    assert learned.transformer.wpe.weight.shape == (16, 32)
    assert not hasattr(learned, "rope_cos")

    rope = GPT(tiny_config(**ARCHS["modern"]))
    assert rope.transformer.wpe is None
    assert rope.rope_cos.shape == rope.rope_sin.shape == (16, 16)  # (block_size, head_size)
    # the tables follow from the config, so checkpoints do not store them
    assert not any("rope" in k for k in rope.state_dict())


def test_get_num_params():
    """get_num_params leaves out the position table only; RoPE models have none to leave out."""
    learned = GPT(tiny_config(**ARCHS["gpt2"]))
    total = sum(p.numel() for p in learned.parameters())
    assert learned.get_num_params(non_embedding=False) == total
    assert learned.get_num_params() == total - learned.transformer.wpe.weight.numel()

    rope = GPT(tiny_config(**ARCHS["modern"]))
    assert rope.get_num_params() == rope.get_num_params(non_embedding=False)


def test_weight_init():
    """Weights start at std 0.02, residual projections at 0.02 / sqrt(2 * n_layer), biases at zero."""
    model = GPT(tiny_config(n_embd=64, n_layer=2))
    block = model.transformer.h[0]
    assert block.attn.c_attn.weight.std().item() == pytest.approx(0.02, rel=0.1)
    # residual projections are scaled down by sqrt(2 * n_layer)
    assert block.attn.c_proj.weight.std().item() == pytest.approx(0.02 / math.sqrt(4), rel=0.1)
    assert block.mlp.c_proj.weight.std().item() == pytest.approx(0.02 / math.sqrt(4), rel=0.1)
    for m in model.modules():
        if isinstance(m, torch.nn.Linear) and m.bias is not None:
            assert torch.count_nonzero(m.bias) == 0


# ---------------------------------------------------------------- GPT: forward


def test_forward_shapes(arch):
    """With targets: logits for every position and a scalar loss. Without: logits for the last position only."""
    model = GPT(tiny_config(**arch))
    idx = torch.randint(0, VOCAB, (2, 10))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, 10, VOCAB)
    assert loss.shape == ()

    logits_last, no_loss = model(idx)
    assert logits_last.shape == (2, 1, VOCAB) and no_loss is None
    torch.testing.assert_close(logits_last[:, 0], logits[:, -1])


def test_initial_loss_is_close_to_uniform(arch):
    """A freshly initialised model predicts close to uniformly, so its loss is about ln(vocab_size)."""
    model = GPT(tiny_config(**arch))
    idx = torch.randint(0, VOCAB, (4, 16))
    _, loss = model(idx, torch.randint(0, VOCAB, (4, 16)))
    assert loss.item() == pytest.approx(math.log(VOCAB), abs=0.1)


def test_targets_of_minus_one_are_ignored():
    """Positions whose target is -1 do not count towards the loss."""
    model = GPT(tiny_config())
    idx = torch.randint(0, VOCAB, (2, 8))
    targets = torch.randint(0, VOCAB, (2, 8))
    targets[:, :4] = -1
    logits, loss = model(idx, targets)
    expected = F.cross_entropy(logits[:, 4:].reshape(-1, VOCAB), targets[:, 4:].reshape(-1))
    torch.testing.assert_close(loss, expected)


def test_sequences_longer_than_block_size_are_rejected():
    """The model cannot run on more tokens than block_size."""
    model = GPT(tiny_config())
    with pytest.raises(AssertionError, match="block size"):
        model(torch.zeros(1, 17, dtype=torch.long))


def test_model_is_causal(arch):
    """Changing later tokens leaves the logits at earlier positions unchanged."""
    model = GPT(tiny_config(**arch)).eval()
    idx = torch.randint(0, VOCAB, (1, 12))
    changed = idx.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % VOCAB
    with torch.no_grad():
        logits, _ = model(idx, idx)
        logits_changed, _ = model(changed, changed)
    torch.testing.assert_close(logits[:, :8], logits_changed[:, :8])


def test_dropout_only_in_train_mode():
    """Dropout makes repeated forwards differ in train mode and is switched off in eval mode."""
    model = GPT(tiny_config(dropout=0.5))
    idx = torch.randint(0, VOCAB, (2, 8))
    model.train()
    assert not torch.allclose(model(idx, idx)[0], model(idx, idx)[0])
    model.eval()
    torch.testing.assert_close(model(idx, idx)[0], model(idx, idx)[0])


def test_model_can_overfit_one_batch(arch):
    """Gradients flow end to end: 200 AdamW steps on one batch cut its loss by more than half."""
    model = GPT(tiny_config(**arch))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randint(0, VOCAB, (2, 8))
    y = torch.randint(0, VOCAB, (2, 8))
    _, first = model(x, y)
    for _ in range(200):
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.5 * first.item()


# ---------------------------------------------------------------- KV cache inside the model


@pytest.mark.parametrize("manual", [False, True])
def test_cached_forward_matches_full_forward(arch, manual):
    """Prefill plus one-token decode steps give the same logits as recomputing the whole prefix."""
    model = GPT(tiny_config(**arch)).eval()
    if manual:
        use_manual_attention(model)
    idx = torch.randint(0, VOCAB, (2, 12))
    cache = KVCache(model.config.n_layer)
    with torch.no_grad():
        logits, _ = model(idx[:, :5], kv_cache=cache)  # prefill
        assert cache.pos == 5
        for t in range(5, 12):
            full, _ = model(idx[:, :t])
            torch.testing.assert_close(logits, full, atol=1e-5, rtol=1e-4)
            logits, _ = model(idx[:, t : t + 1], kv_cache=cache)  # decode one token
            assert cache.pos == t + 1
        full, _ = model(idx)
        torch.testing.assert_close(logits, full, atol=1e-5, rtol=1e-4)


def test_cache_takes_one_token_at_a_time_after_prefill():
    """Once the cache holds tokens, feeding several new tokens at once is rejected."""
    model = GPT(tiny_config()).eval()
    cache = KVCache(model.config.n_layer)
    with torch.no_grad():
        model(torch.randint(0, VOCAB, (1, 4)), kv_cache=cache)
        with pytest.raises(AssertionError, match="one token at a time"):
            model(torch.randint(0, VOCAB, (1, 2)), kv_cache=cache)


def test_cache_cannot_grow_past_block_size():
    """A full cache (block_size tokens) cannot take another token."""
    model = GPT(tiny_config()).eval()
    cache = KVCache(model.config.n_layer)
    with torch.no_grad():
        model(torch.randint(0, VOCAB, (1, 16)), kv_cache=cache)
        with pytest.raises(AssertionError, match="block size"):
            model(torch.randint(0, VOCAB, (1, 1)), kv_cache=cache)


# ---------------------------------------------------------------- generation


@pytest.mark.parametrize("use_cache", [False, True])
def test_generate_extends_the_prompt(use_cache):
    """generate keeps the prompt and appends max_new_tokens valid token ids to every row."""
    model = GPT(tiny_config()).eval()
    prompt = torch.randint(0, VOCAB, (3, 4))
    out = model.generate(prompt, 6, use_cache=use_cache)
    assert out.shape == (3, 10)
    assert torch.equal(out[:, :4], prompt)
    assert out.min() >= 0 and out.max() < VOCAB


def greedy(model, idx, n):
    """Reference greedy decoding: full recompute, argmax, crop to block_size."""
    bs = model.config.block_size
    for _ in range(n):
        logits, _ = model(idx[:, -bs:])
        idx = torch.cat((idx, logits[:, -1].argmax(-1, keepdim=True)), dim=1)
    return idx


@pytest.mark.parametrize("manual", [False, True])
def test_cached_and_uncached_greedy_generation_agree(arch, manual):
    """With top_k=1, generate gives the reference greedy tokens with and without the cache, past block_size too."""
    model = GPT(tiny_config(**arch)).eval()
    if manual:
        use_manual_attention(model)
    prompt = torch.randint(0, VOCAB, (2, 5))
    # 30 new tokens run well past block_size (16), so the cache is rebuilt along the way
    with torch.no_grad():
        expected = greedy(model, prompt, 30)
    torch.testing.assert_close(model.generate(prompt, 30, top_k=1, use_cache=False), expected)
    torch.testing.assert_close(model.generate(prompt, 30, top_k=1, use_cache=True), expected)


def test_top_k_only_samples_from_the_k_most_likely_tokens():
    """Even at a high temperature, top_k=3 samples only among the 3 highest logits."""
    model = GPT(tiny_config()).eval()
    prompt = torch.randint(0, VOCAB, (1, 5))
    with torch.no_grad():
        logits, _ = model(prompt)
    allowed = set(logits[0, -1].topk(3).indices.tolist())
    # a high temperature flattens the distribution, so without top_k many tokens would appear
    out = model.generate(prompt.expand(500, -1), 1, temperature=5.0, top_k=3)
    sampled = set(out[:, -1].tolist())
    assert sampled <= allowed
    assert len(sampled) > 1


def test_generate_is_reproducible_with_a_seed():
    """The same seed gives the same sampled tokens."""
    model = GPT(tiny_config()).eval()
    prompt = torch.randint(0, VOCAB, (1, 4))
    torch.manual_seed(42)
    a = model.generate(prompt, 10, temperature=1.0)
    torch.manual_seed(42)
    b = model.generate(prompt, 10, temperature=1.0)
    assert torch.equal(a, b)


# ---------------------------------------------------------------- helpers


def test_crop_block_size():
    """crop_block_size shrinks wpe and the causal mask, keeps short-sequence outputs, and cannot grow."""
    model = GPT(tiny_config(**ARCHS["gpt2"])).eval()
    use_manual_attention(model)
    idx = torch.randint(0, VOCAB, (1, 6))
    with torch.no_grad():
        before, _ = model(idx, idx)
    model.crop_block_size(8)
    assert model.config.block_size == 8
    assert model.transformer.wpe.weight.shape == (8, 32)
    assert model.transformer.h[0].attn.bias.shape == (1, 1, 8, 8)
    with torch.no_grad():
        after, _ = model(idx, idx)
    torch.testing.assert_close(before, after)  # the first positions are kept as they were
    with pytest.raises(AssertionError):
        model(torch.zeros(1, 9, dtype=torch.long))
    with pytest.raises(AssertionError):
        model.crop_block_size(12)  # can only shrink


def test_from_checkpoint_strips_the_compile_prefix(arch):
    """A checkpoint saved from a torch.compile'd model ('_orig_mod.' keys) loads into an identical model."""
    cfg = tiny_config(**arch)
    src = GPT(cfg).eval()
    checkpoint = {
        "model_args": asdict(cfg),
        "model": {"_orig_mod." + k: v for k, v in src.state_dict().items()},
    }
    dst = GPT.from_checkpoint(checkpoint).eval()
    for k, v in src.state_dict().items():
        assert torch.equal(dst.state_dict()[k], v)
    idx = torch.randint(0, VOCAB, (1, 8))
    with torch.no_grad():
        torch.testing.assert_close(src(idx, idx)[0], dst(idx, idx)[0])


def test_configure_optimizers_decays_only_matrices():
    """AdamW decays 2D+ tensors only, holds every parameter exactly once, and is not fused on CPU."""
    model = GPT(tiny_config())
    opt = model.configure_optimizers(weight_decay=0.1, learning_rate=3e-4, betas=(0.9, 0.95), device_type="cpu")
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() < 2 for p in no_decay["params"])
    # every parameter exactly once (the tied embedding is not counted twice)
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(model.parameters()))
    assert decay["lr"] == 3e-4 and decay["betas"] == (0.9, 0.95)
    assert not opt.defaults.get("fused")  # fused AdamW is for CUDA only


def test_estimate_mfu():
    """estimate_mfu follows the PaLM FLOP formula and scales inversely with the step time."""
    model = GPT(tiny_config())
    cfg = model.config
    N = model.get_num_params()
    L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
    expected = (6 * N + 12 * L * H * Q * T) * T * 4 / 0.5 / 312e12
    assert model.estimate_mfu(4, 0.5) == pytest.approx(expected)
    assert model.estimate_mfu(4, 0.25) == pytest.approx(2 * expected)  # twice as fast, twice the MFU


# ---------------------------------------------------------------- mixture of experts

from model import ExpertLinear, MoEMLP, moe_hidden_size  # noqa: E402

MOE = dict(norm="rmsnorm", mlp="moe", pos_emb="rope", n_expert=4, n_expert_active=2)


def tiny_moe(**overrides):
    return GPT(GPTConfig(block_size=16, vocab_size=VOCAB, n_layer=2, n_head=2, n_embd=32, **{**MOE, **overrides}))


def test_moe_hidden_size_defaults_to_the_dense_swiglu_split_over_active_experts():
    assert moe_hidden_size(GPTConfig(n_embd=1024, mlp="moe")) == 1344  # 2752 / 2 = 1376, floored to 64s
    assert moe_hidden_size(GPTConfig(n_embd=768, mlp="moe")) == 1024  # 2048 / 2
    assert moe_hidden_size(GPTConfig(n_embd=768, mlp="moe", moe_hidden=500)) == 500


def test_moe_mlp_output_shape_and_stats():
    mlp = MoEMLP(GPTConfig(n_embd=32, mlp="moe", n_expert=4, n_expert_active=2))
    for m in mlp.modules():
        if isinstance(m, ExpertLinear):
            torch.nn.init.normal_(m.weight, std=0.02)
    y, (lb, z, drop, load) = mlp(torch.randn(3, 5, 32))
    assert y.shape == (3, 5, 32)
    assert lb.item() >= 1.0 - 1e-5  # E * sum f*P is at least 1 (perfect balance)
    assert torch.isfinite(z) and 0.0 <= drop.item() <= 1.0
    assert load.shape == (4,) and load.sum().item() == pytest.approx(3 * 5 * 2)


def test_moe_drops_tokens_over_capacity_in_training_but_never_in_eval():
    torch.manual_seed(0)
    mlp = MoEMLP(GPTConfig(n_embd=32, mlp="moe", n_expert=4, n_expert_active=1, capacity_factor=0.25))
    torch.nn.init.normal_(mlp.c_fc.weight, std=0.02)
    torch.nn.init.normal_(mlp.c_proj.weight, std=0.02)
    x = torch.randn(2, 16, 32)
    mlp.train()
    _, (_, _, drop, _) = mlp(x)
    assert drop.item() >= 0.75 - 1e-6  # capacity 0.25 x fair share: at most a quarter of tokens fit
    mlp.eval()
    _, (_, _, drop, _) = mlp(x)
    assert drop.item() == 0.0


def test_moe_without_drops_gives_the_same_output_in_train_and_eval():
    model = tiny_moe(capacity_factor=100.0)
    x = torch.randint(0, VOCAB, (2, 16))
    model.train()
    a = model(x, x)[0]
    model.eval()
    b = model(x, x)[0]
    torch.testing.assert_close(a, b)


def test_moe_every_expert_and_the_router_get_gradients():
    torch.manual_seed(0)
    model = tiny_moe()
    x = torch.randint(0, VOCAB, (4, 16))
    _, loss, aux = model(x, x, return_aux=True)
    (loss + aux["aux_loss"]).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    for block in model.transformer.h:
        assert (block.mlp.c_fc.weight.grad.abs().sum(dim=(1, 2)) > 0).all()  # each expert got tokens


def test_return_aux_is_zero_for_dense_and_loss_is_plain_cross_entropy():
    dense = GPT(GPTConfig(block_size=16, vocab_size=VOCAB, n_layer=1, n_head=2, n_embd=32))
    x = torch.randint(0, VOCAB, (2, 16))
    logits, loss, aux = dense(x, x, return_aux=True)
    assert all(v.item() == 0.0 for v in aux.values())
    moe = tiny_moe().eval()
    logits, loss, aux = moe(x, x, return_aux=True)
    torch.testing.assert_close(loss, F.cross_entropy(logits.view(-1, VOCAB), x.view(-1)))
    assert aux["aux_loss"] > 0


def test_moe_active_params_count_only_the_routed_experts():
    with torch.device("meta"):
        big = GPT(GPTConfig(n_layer=12, n_head=16, n_embd=1024, norm="rmsnorm", mlp="moe", pos_emb="rope"))
    expert = 3 * 1024 * 1344  # one SwiGLU expert: gate, up, down
    assert big.get_num_params() - big.get_num_active_params() == 12 * 6 * expert  # 6 of 8 experts idle
    assert round(big.get_num_params() / 1e6) == 498 and round(big.get_num_active_params() / 1e6) == 201
    dense = GPT(GPTConfig(block_size=16, vocab_size=VOCAB, n_layer=1, n_head=2, n_embd=32))
    assert dense.get_num_active_params() == dense.get_num_params()


def test_moe_router_is_not_weight_decayed():
    model = tiny_moe()
    opt = model.configure_optimizers(0.1, 1e-3, (0.9, 0.95), "cpu")
    decayed = {id(p) for p in opt.param_groups[0]["params"]}
    for block in model.transformer.h:
        assert id(block.mlp.router.weight) not in decayed
        assert id(block.mlp.c_fc.weight) in decayed


def test_moe_expert_c_proj_gets_the_scaled_residual_init():
    torch.manual_seed(0)
    model = GPT(GPTConfig(block_size=16, vocab_size=VOCAB, n_layer=8, n_head=2, n_embd=64, **MOE))
    std = model.transformer.h[0].mlp.c_proj.weight.std().item()
    assert std == pytest.approx(0.02 / math.sqrt(2 * 8), rel=0.1)


def test_moe_cached_and_uncached_greedy_generation_agree():
    torch.manual_seed(0)
    model = tiny_moe().eval()
    idx = torch.randint(0, VOCAB, (1, 4))
    a = model.generate(idx, 10, top_k=1, use_cache=True)
    b = model.generate(idx, 10, top_k=1, use_cache=False)
    assert torch.equal(a, b)


def test_moe_from_checkpoint_round_trip():
    model = tiny_moe()
    ckpt = {"model": model.state_dict(), "model_args": asdict(model.config)}
    clone = GPT.from_checkpoint(ckpt)
    x = torch.randint(0, VOCAB, (2, 16))
    model.eval(), clone.eval()
    torch.testing.assert_close(model(x, x)[1], clone(x, x)[1])


# ---------------------------------------------------------------- defaults off: bit-identity & legacy checkpoints

from model import moe_shared_hidden_size  # noqa: E402


def test_defaults_off_are_bit_identical_to_baseline_and_load_old_checkpoints():
    """With every new switch at its default, fixed-seed logits match the pre-change code bit-for-bit,
    and checkpoints saved before the new GPTConfig fields existed still load identically."""
    expected_first4 = {
        "gpt2": [0.3833668828010559, -0.20693354308605194, -0.08229152113199234, -0.19557082653045654],
        "llama": [0.6602293252944946, -0.14783240854740143, -0.3063189685344696, -0.0026964552234858274],
        "moe": [0.5377640128135681, -0.17647987604141235, 0.09132886677980423, -0.006956677418202162],
    }
    expected_loss = {
        "gpt2": 3.719841718673706,
        "llama": 3.562969923019409,
        "moe": 3.562908172607422,
    }
    configs = {
        "gpt2": {},
        "llama": dict(norm="rmsnorm", mlp="swiglu", pos_emb="rope"),
        "moe": dict(norm="rmsnorm", mlp="moe", pos_emb="rope", n_expert=4, n_expert_active=2),
    }
    idx = torch.arange(16).view(2, 8)
    for name, kw in configs.items():
        torch.manual_seed(42)
        m = GPT(GPTConfig(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=32, **kw)).eval()
        with torch.no_grad():
            logits, loss = m(idx, idx)
        assert logits[0, 0, :4].tolist() == expected_first4[name]
        assert loss.item() == expected_loss[name]

        # with default moe_balance='aux_loss', no expert_bias buffer is registered
        assert not any("expert_bias" in k for k in m.state_dict())

        # strip every newly added GPTConfig field to simulate an older checkpoint
        legacy_args = asdict(m.config)
        for key in (
            "qk_norm", "value_residual", "moe_shared_experts", "moe_shared_hidden",
            "moe_balance", "moe_router", "moe_dense_layers", "moe_router_center", "moe_aux_sigmoid_p",
            "loop", "loop_prelude", "loop_recur", "loop_coda", "loop_r_infer",
        ):
            del legacy_args[key]
        reloaded = GPT.from_checkpoint({"model": m.state_dict(), "model_args": legacy_args}).eval()
        with torch.no_grad():
            logits2, loss2 = reloaded(idx, idx)
        assert torch.equal(logits, logits2) and torch.equal(loss, loss2)


# ---------------------------------------------------------------- QK-Norm & Value Residual


def test_qk_norm_and_value_residual_params_and_adamw_no_decay():
    """QK-Norm adds per-head RMSNorm gains for q and k; Value Residual adds v_lambda (init 0.5) on layers > 0;
    all of them land in AdamW's no-weight-decay group."""
    cfg = tiny_config(n_layer=3, n_head=4, n_embd=32, norm="rmsnorm", mlp="swiglu", pos_emb="rope",
                      qk_norm=True, value_residual=True)
    model = GPT(cfg)
    assert not hasattr(model.transformer.h[0].attn, "v_lambda")
    for i, block in enumerate(model.transformer.h):
        assert block.attn.q_norm.weight.shape == (8,)
        assert block.attn.k_norm.weight.shape == (8,)
        if i > 0:
            assert block.attn.v_lambda.shape == ()
            assert block.attn.v_lambda.item() == pytest.approx(0.5)

    opt = model.configure_optimizers(0.1, 1e-3, (0.9, 0.95), "cpu")
    decayed = {id(p) for p in opt.param_groups[0]["params"]}
    nodecayed = {id(p) for p in opt.param_groups[1]["params"]}
    for i, block in enumerate(model.transformer.h):
        assert id(block.attn.q_norm.weight) in nodecayed and id(block.attn.q_norm.weight) not in decayed
        assert id(block.attn.k_norm.weight) in nodecayed and id(block.attn.k_norm.weight) not in decayed
        if i > 0:
            assert id(block.attn.v_lambda) in nodecayed and id(block.attn.v_lambda) not in decayed


@pytest.mark.parametrize("qk_norm,value_residual", [(True, False), (False, True), (True, True)],
                         ids=["qk_norm", "value_residual", "both"])
@pytest.mark.parametrize("manual", [False, True], ids=["flash", "manual"])
def test_qk_norm_and_value_residual_cached_matches_uncached(qk_norm, value_residual, manual):
    """With QK-Norm and/or Value Residual (and non-trivial learned gains/lambdas), KVCache forward
    and greedy generate match uncached forward/generate, including past block_size."""
    torch.manual_seed(7)
    cfg = tiny_config(n_layer=3, n_head=2, n_embd=32, norm="rmsnorm", mlp="swiglu", pos_emb="rope",
                      qk_norm=qk_norm, value_residual=value_residual)
    model = GPT(cfg).eval()
    with torch.no_grad():
        for i, block in enumerate(model.transformer.h):
            if qk_norm:
                block.attn.q_norm.weight.normal_(mean=1.0, std=0.3)
                block.attn.k_norm.weight.normal_(mean=1.0, std=0.3)
            if value_residual and i > 0:
                block.attn.v_lambda.fill_(0.25 if i == 1 else 0.8)
    if manual:
        use_manual_attention(model)

    # step-by-step cached forward matches full forward
    idx = torch.randint(0, VOCAB, (2, 12))
    cache = KVCache(cfg.n_layer)
    with torch.no_grad():
        logits, _ = model(idx[:, :5], kv_cache=cache)
        for t in range(5, 12):
            full, _ = model(idx[:, :t])
            torch.testing.assert_close(logits, full, atol=1e-5, rtol=1e-4)
            logits, _ = model(idx[:, t:t + 1], kv_cache=cache)
        full, _ = model(idx)
        torch.testing.assert_close(logits, full, atol=1e-5, rtol=1e-4)

    # greedy generation past block_size (16) matches between use_cache=True and use_cache=False
    prompt = torch.randint(0, VOCAB, (2, 5))
    cached = model.generate(prompt, 24, top_k=1, use_cache=True)
    uncached = model.generate(prompt, 24, top_k=1, use_cache=False)
    assert torch.equal(cached, uncached)


def test_qk_norm_and_value_residual_bf16_autocast():
    """QK-Norm + Value Residual runs forward and backward cleanly under bfloat16 autocast."""
    cfg = tiny_config(n_layer=2, norm="rmsnorm", mlp="swiglu", pos_emb="rope", qk_norm=True, value_residual=True)
    model = GPT(cfg)
    x = torch.randint(0, VOCAB, (2, 8))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, loss = model(x, x)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.transformer.h[1].attn.v_lambda.grad is not None
    assert model.transformer.h[0].attn.q_norm.weight.grad is not None


# ---------------------------------------------------------------- MoE shared expert


def test_moe_shared_expert_auto_sizes_and_active_params():
    """Auto hidden sizes keep active MLP params matched to dense SwiGLU, and explicit overrides still win."""
    # 768d: dense SwiGLU hidden = 2048 -> shared 1024, routed 512 -> active hidden 1024 + 2*512 = 2048 exact
    cfg_768 = GPTConfig(n_layer=2, n_head=12, n_embd=768, bias=False, norm="rmsnorm", mlp="moe", pos_emb="rope",
                        n_expert=8, n_expert_active=2, moe_shared_experts=1)
    assert moe_shared_hidden_size(cfg_768) == 1024
    assert moe_hidden_size(cfg_768) == 512
    with torch.device("meta"):
        moe_768 = GPT(cfg_768)
        dense_768 = GPT(GPTConfig(n_layer=2, n_head=12, n_embd=768, bias=False, norm="rmsnorm", mlp="swiglu", pos_emb="rope"))
    router_params = 2 * 768 * 8
    assert moe_768.get_num_active_params() - router_params == dense_768.get_num_params()

    # 1024d (Run 4): dense 2752 -> shared 1408, routed 704
    cfg_1024 = GPTConfig(n_layer=12, n_head=16, n_embd=1024, norm="rmsnorm", mlp="moe", pos_emb="rope",
                         n_expert=8, n_expert_active=2, moe_shared_experts=1)
    assert moe_shared_hidden_size(cfg_1024) == 1408
    assert moe_hidden_size(cfg_1024) == 704
    with torch.device("meta"):
        big_shared = GPT(cfg_1024)
        big_dense = GPT(GPTConfig(n_layer=12, n_head=16, n_embd=1024, norm="rmsnorm", mlp="swiglu", pos_emb="rope"))
    assert big_shared.get_num_params() == 361_584_640
    assert big_shared.get_num_active_params() == 205_871_104
    assert abs(big_shared.get_num_active_params() - big_dense.get_num_params()) / big_dense.get_num_params() < 0.02

    # explicit overrides still work
    cfg_ov = GPTConfig(n_embd=768, mlp="moe", moe_shared_experts=1, moe_hidden=320, moe_shared_hidden=640)
    assert moe_hidden_size(cfg_ov) == 320 and moe_shared_hidden_size(cfg_ov) == 640


def test_moe_shared_expert_output_dropped_tokens_and_dropless_eval():
    """Every token gets the shared expert output even when dropped by capacity; eval stays dropless."""
    torch.manual_seed(0)
    cfg = GPTConfig(n_embd=32, mlp="moe", n_expert=4, n_expert_active=1,
                    moe_shared_experts=1, capacity_factor=0.25)
    mlp = MoEMLP(cfg)
    with torch.no_grad():
        torch.nn.init.normal_(mlp.c_fc.weight, std=0.05)
        torch.nn.init.normal_(mlp.c_proj.weight, std=0.05)
        torch.nn.init.normal_(mlp.shared.c_fc.weight, std=0.05)
        torch.nn.init.normal_(mlp.shared.c_proj.weight, std=0.05)
    x = torch.randn(2, 16, 32)
    mlp.train()
    y, (lb, z, drop, _) = mlp(x)
    assert y.shape == x.shape
    assert drop.item() >= 0.75 - 1e-6  # most tokens dropped by routed capacity
    # compare against routed weights zeroed: dropped tokens must still carry the exact shared output
    shared_out = mlp.shared(x)
    assert shared_out.abs().max() > 1e-3
    with torch.no_grad():
        mlp.c_proj.weight.zero_()
        y_dropped_routed, (_, _, drop2, _) = mlp(x)
    assert drop2.item() >= 0.75 - 1e-6
    torch.testing.assert_close(y_dropped_routed, shared_out)

    # eval is dropless
    mlp.eval()
    _, (_, _, eval_drop, _) = mlp(x)
    assert eval_drop.item() == 0.0


def test_moe_shared_expert_c_proj_scaled_init_and_checkpoint_round_trip():
    """shared.c_proj gets GPT-2's scaled residual init and checkpoints round-trip cleanly."""
    torch.manual_seed(0)
    cfg = GPTConfig(block_size=16, vocab_size=VOCAB, n_layer=8, n_head=2, n_embd=64,
                    norm="rmsnorm", mlp="moe", pos_emb="rope", n_expert=4, n_expert_active=2,
                    moe_shared_experts=1, qk_norm=True, value_residual=True)
    model = GPT(cfg)
    std = model.transformer.h[0].mlp.shared.c_proj.weight.std().item()
    assert std == pytest.approx(0.02 / math.sqrt(2 * 8), rel=0.15)

    # gradients reach routed experts, router, shared expert, qk_norm and v_lambda
    x = torch.randint(0, VOCAB, (4, 16))
    _, loss, aux = model(x, x, return_aux=True)
    (loss + aux["aux_loss"]).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name

    # checkpoint round trip
    ckpt = {"model": model.state_dict(), "model_args": asdict(model.config)}
    clone = GPT.from_checkpoint(ckpt).eval()
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x, x)[0], clone(x, x)[0])


# ---------------------------------------------------------------- MoE auxiliary-loss-free load balancing (DeepSeek-V3)


def test_moe_aux_free_bias_affects_selection_only_not_mixing_weights():
    """A large positive expert_bias forces expert j to be selected for every token, while mixing weights
    still equal the renormalised unbiased softmax probabilities of the chosen experts."""
    torch.manual_seed(0)
    cfg = GPTConfig(n_embd=16, mlp="moe", n_expert=4, n_expert_active=2,
                    moe_balance="aux_free", capacity_factor=100.0)
    mlp = MoEMLP(cfg).eval()
    with torch.no_grad():
        torch.nn.init.normal_(mlp.c_fc.weight, std=0.2)
        torch.nn.init.normal_(mlp.c_proj.weight, std=0.2)
        torch.nn.init.normal_(mlp.router.weight, std=0.5)
        # huge bias on expert 2 forces it to be picked for every token
        mlp.expert_bias.copy_(torch.tensor([0.0, 0.0, 100.0, 0.0]))

    x = torch.randn(2, 6, 16)
    with torch.no_grad():
        y, (_, _, _, load) = mlp(x)
    # expert 2 selected for all 12 tokens
    assert load[2].item() == 12.0 and load.sum().item() == 24.0

    # manually compute expected output using biased selection and unbiased renormalised probs
    xf = x.reshape(-1, 16)
    probs = F.linear(xf.float(), mlp.router.weight.float()).softmax(dim=-1)
    _, top_i = (probs + mlp.expert_bias).topk(2, dim=-1)
    assert (top_i[:, 0] == 2).all()
    top_w = probs.gather(-1, top_i)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)
    # verify mixing weights are NOT dominated by the +100 bias (biased softmax would put ~1.0 on expert 2)
    assert (top_w[:, 0] < 0.9).any()

    expected = torch.zeros_like(xf)
    for t in range(xf.size(0)):
        for c in range(2):
            e = top_i[t, c].item()
            h = xf[t:t + 1] @ mlp.c_fc.weight[e]
            g, u = h.chunk(2, dim=-1)
            out_e = (F.silu(g) * u) @ mlp.c_proj.weight[e]
            expected[t] += top_w[t, c] * out_e[0]
    torch.testing.assert_close(y, expected.view_as(x), atol=1e-5, rtol=1e-5)


def test_moe_aux_free_does_not_update_bias_in_forward_or_eval():
    """Forward passes (in train or eval mode) never mutate expert_bias."""
    model = tiny_moe(moe_balance="aux_free")
    with torch.no_grad():
        for b in model.transformer.h:
            b.mlp.expert_bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
    before = [b.mlp.expert_bias.clone() for b in model.transformer.h]
    x = torch.randint(0, VOCAB, (2, 16))
    for mode in (True, False):
        model.train(mode)
        model(x, x, return_aux=True)
        for b, ref in zip(model.transformer.h, before):
            assert torch.equal(b.mlp.expert_bias, ref)


def test_moe_sigmoid_gating_matches_stack_exp_prototype_exactly():
    """Production moe_router='sigmoid' matches experiments/stack_ablation/stack_exp.py lines 174-177
    verbatim (expert index sets per token, normalised mixing weights, and full dropless MoE output),
    for both zero and non-zero expert_bias."""
    def prototype_gate(router_linear, sel_bias, xf, k):
        # verbatim from experiments/stack_ablation/stack_exp.py lines 174-177
        scores = torch.sigmoid(router_linear(xf).float())                 # (N, E)
        idx = torch.topk(scores + sel_bias, k, dim=-1).indices            # bias only affects selection
        w = scores.gather(1, idx)
        w = (w / (w.sum(-1, keepdim=True) + 1e-9)).to(xf.dtype)
        return idx, w

    torch.manual_seed(42)
    E, k, C = 6, 2, 8  # C > E so each expert can emit standard basis vector e_e
    H = 4
    cfg = GPTConfig(
        n_embd=C, mlp="moe", n_expert=E, n_expert_active=k,
        moe_hidden=H, moe_shared_experts=0, moe_balance="aux_free", moe_router="sigmoid",
        capacity_factor=100.0,
    )
    mlp = MoEMLP(cfg).eval()
    # make expert e output the exact standard basis vector e_e when x[..., -1] == 1.0,
    # so y[..., :E] directly reveals the chosen expert indices and their exact mixing weights
    inv_silu_1 = 1.0 / F.silu(torch.tensor(1.0)).item()
    with torch.no_grad():
        torch.nn.init.normal_(mlp.router.weight, std=0.8)
        mlp.router.weight[:, -1].zero_()
        mlp.c_fc.weight.zero_()
        mlp.c_proj.weight.zero_()
        for e in range(E):
            mlp.c_fc.weight[e, -1, 0] = 1.0
            mlp.c_fc.weight[e, -1, H] = inv_silu_1
            mlp.c_proj.weight[e, 0, e] = 1.0

    x = torch.randn(3, 5, C)
    x[..., -1] = 1.0
    xf = x.reshape(-1, C)

    for bias_vals in (
        torch.zeros(E),
        torch.tensor([0.35, -0.45, 0.15, -0.25, 0.55, -0.10]),
    ):
        with torch.no_grad():
            mlp.expert_bias.copy_(bias_vals)
            y, (_, _, _, load) = mlp(x)
            ref_idx, ref_w = prototype_gate(mlp.router, bias_vals, xf, k)

        # check every token's chosen expert index set and exact mixing weights
        yf = y.reshape(-1, C)[:, :E]
        for t in range(xf.size(0)):
            chosen_prod = set((yf[t] > 0).nonzero(as_tuple=True)[0].tolist())
            chosen_ref = set(ref_idx[t].tolist())
            assert chosen_prod == chosen_ref
            prod_w = torch.tensor([yf[t, e].item() for e in ref_idx[t].tolist()])
            torch.testing.assert_close(prod_w, ref_w[t], atol=1e-6, rtol=1e-6)

        # per-expert load counts also match the prototype's token-count definition
        ref_load = torch.tensor([(ref_idx == e).any(-1).sum().float() for e in range(E)])
        assert torch.equal(load, ref_load)

    # full forward parity with random routed + shared weights and non-zero bias
    cfg_full = GPTConfig(
        n_embd=16, mlp="moe", n_expert=6, n_expert_active=2,
        moe_hidden=8, moe_shared_experts=1, moe_shared_hidden=12,
        moe_balance="aux_free", moe_router="sigmoid", capacity_factor=100.0,
    )
    mlp_full = MoEMLP(cfg_full).eval()
    with torch.no_grad():
        torch.nn.init.normal_(mlp_full.router.weight, std=0.6)
        torch.nn.init.normal_(mlp_full.c_fc.weight, std=0.2)
        torch.nn.init.normal_(mlp_full.c_proj.weight, std=0.2)
        torch.nn.init.normal_(mlp_full.shared.c_fc.weight, std=0.2)
        torch.nn.init.normal_(mlp_full.shared.c_proj.weight, std=0.2)
        bias_full = torch.tensor([-0.3, 0.4, -0.1, 0.25, -0.5, 0.15])
        mlp_full.expert_bias.copy_(bias_full)

    x_full = torch.randn(2, 7, 16)
    xf_full = x_full.reshape(-1, 16)
    with torch.no_grad():
        y_prod, _ = mlp_full(x_full)
        idx_ref, w_ref = prototype_gate(mlp_full.router, bias_full, xf_full, 2)
        out_ref = mlp_full.shared(xf_full)
        for e in range(6):
            hit = idx_ref == e
            rows = hit.any(-1).nonzero(as_tuple=True)[0]
            if rows.numel():
                we = (w_ref * hit).sum(-1)[rows].unsqueeze(-1)
                h = xf_full[rows] @ mlp_full.c_fc.weight[e]
                g, u = h.chunk(2, dim=-1)
                exp_out = (F.silu(g) * u) @ mlp_full.c_proj.weight[e]
                out_ref = out_ref.index_add(0, rows, we * exp_out)
    torch.testing.assert_close(y_prod, out_ref.view_as(x_full), atol=1e-5, rtol=1e-5)


def test_moe_sigmoid_selection_only_large_bias():
    """In sigmoid aux_free mode, a large positive bias selects expert j for every token, while
    mixing weights still come from the unbiased sigmoid scores."""
    torch.manual_seed(1)
    cfg = GPTConfig(n_embd=16, mlp="moe", n_expert=4, n_expert_active=2,
                    moe_balance="aux_free", moe_router="sigmoid", capacity_factor=100.0)
    mlp = MoEMLP(cfg).eval()
    with torch.no_grad():
        torch.nn.init.normal_(mlp.c_fc.weight, std=0.2)
        torch.nn.init.normal_(mlp.c_proj.weight, std=0.2)
        torch.nn.init.normal_(mlp.router.weight, std=0.5)
        mlp.expert_bias.copy_(torch.tensor([0.0, 0.0, 100.0, 0.0]))

    x = torch.randn(2, 6, 16)
    with torch.no_grad():
        y, (_, _, _, load) = mlp(x)
    assert load[2].item() == 12.0 and load.sum().item() == 24.0

    xf = x.reshape(-1, 16)
    scores = torch.sigmoid(F.linear(xf.float(), mlp.router.weight.float()))
    _, top_i = (scores + mlp.expert_bias).topk(2, dim=-1)
    assert (top_i[:, 0] == 2).all()
    top_w = scores.gather(-1, top_i)
    top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-9)
    # unbiased sigmoid scores are both in (0, 1), so expert 2 does NOT dominate with ~1.0 weight
    assert (top_w[:, 0] < 0.85).all()

    expected = torch.zeros_like(xf)
    for t in range(xf.size(0)):
        for c in range(2):
            e = top_i[t, c].item()
            h = xf[t:t + 1] @ mlp.c_fc.weight[e]
            g, u = h.chunk(2, dim=-1)
            expected[t] += top_w[t, c] * ((F.silu(g) * u) @ mlp.c_proj.weight[e])[0]
    torch.testing.assert_close(y, expected.view_as(x), atol=1e-5, rtol=1e-5)


def test_moe_zero_aux_and_z_coefs_give_exact_zero_loss_and_no_grad():
    """With moe_aux_loss_coef=0.0 and moe_z_loss_coef=0.0, aux_loss is exactly 0, contributes no
    gradient, and skips multiplying by lb_loss/z_loss (no 0 * inf -> NaN risk)."""
    torch.manual_seed(0)
    cfg = GPTConfig(
        block_size=16, vocab_size=VOCAB, n_layer=2, n_head=2, n_embd=32,
        norm="rmsnorm", mlp="moe", pos_emb="rope", n_expert=4, n_expert_active=2,
        moe_shared_experts=1, moe_balance="aux_free", moe_router="sigmoid",
        moe_aux_loss_coef=0.0, moe_z_loss_coef=0.0,
    )
    m1 = GPT(cfg)
    m2 = GPT(cfg)
    m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, VOCAB, (2, 16))

    _, loss1, aux1 = m1(x, x, return_aux=True)
    assert aux1["aux_loss"].item() == 0.0
    assert not aux1["aux_loss"].requires_grad
    (loss1 + aux1["aux_loss"]).backward()

    _, loss2 = m2(x, x)
    loss2.backward()
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1.grad, p2.grad)


def test_moe_router_weight_decay_switch_in_configure_optimizers():
    """configure_optimizers puts MoE routers in no-decay by default, and in decay when router_weight_decay=True."""
    model = tiny_moe(moe_balance="aux_free", moe_router="sigmoid")
    opt_off = model.configure_optimizers(0.1, 1e-3, (0.9, 0.95), "cpu", router_weight_decay=False)
    dec_off = {id(p) for p in opt_off.param_groups[0]["params"]}
    nodec_off = {id(p) for p in opt_off.param_groups[1]["params"]}
    assert dec_off.isdisjoint(nodec_off)
    assert len(dec_off) + len(nodec_off) == len(list(model.parameters()))
    for block in model.transformer.h:
        assert id(block.mlp.router.weight) in nodec_off

    opt_on = model.configure_optimizers(0.1, 1e-3, (0.9, 0.95), "cpu", router_weight_decay=True)
    dec_on = {id(p) for p in opt_on.param_groups[0]["params"]}
    nodec_on = {id(p) for p in opt_on.param_groups[1]["params"]}
    assert dec_on.isdisjoint(nodec_on)
    assert len(dec_on) + len(nodec_on) == len(list(model.parameters()))
    for block in model.transformer.h:
        assert id(block.mlp.router.weight) in dec_on


# ---------------------------------------------------------------- Looped transformer (loop='add')


def tiny_looped_moe(**overrides):
    kw = dict(
        block_size=16, vocab_size=VOCAB, n_layer=4, n_head=2, n_embd=32,
        dropout=0.0, norm="rmsnorm", mlp="moe", pos_emb="rope",
        n_expert=4, n_expert_active=2, moe_shared_experts=1,
        moe_balance="aux_free", moe_router="sigmoid",
        moe_aux_loss_coef=0.0, moe_z_loss_coef=0.0,
        qk_norm=True, value_residual=True,
        loop="add", loop_prelude=1, loop_recur=2, loop_coda=1, loop_r_infer=2,
    )
    kw.update(overrides)
    return GPT(GPTConfig(**kw))


def test_loop_add_matches_run6_ablation_prototype_exactly():
    """Production GPT.forward with loop='add' matches run6_ablation.py's loop control flow verbatim
    for r in {1, 2, 4} and loop_bptt in {None, 2}, in both eval and train (dropout=0) modes."""
    from contextlib import nullcontext

    def prototype_reference_forward(model, idx, targets, r, bptt):
        # verbatim control flow from experiments/run6_ablation/run6_ablation.py lines 273-294
        T = idx.size(1)
        x = model.transformer.drop(model.transformer.wte(idx))
        rope = (model.rope_cos[:T], model.rope_sin[:T])
        v1 = None
        P, R = model.config.loop_prelude, model.config.loop_recur
        prelude = model.transformer.h[:P]
        recur = model.transformer.h[P:P + R]
        coda = model.transformer.h[P + R:]
        for b in prelude:
            x, v1 = b(x, rope, None, 0, None, v1=v1, return_v1=True)
        e = x
        h = e
        for i in range(r):
            ctx = torch.no_grad() if (bptt is not None and i < r - bptt) else nullcontext()
            with ctx:
                h = model.transformer.inj_norm(h + e)
                for b in recur:
                    h, _ = b(h, rope, None, 0, None, v1=v1, return_v1=True)
        for b in coda:
            h, v1 = b(h, rope, None, 0, None, v1=v1, return_v1=True)
        logits = model.lm_head(model.transformer.ln_f(h))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss

    torch.manual_seed(7)
    model = tiny_looped_moe()
    with torch.no_grad():
        model.transformer.inj_norm.weight.normal_(mean=1.0, std=0.2)
        for i, b in enumerate(model.transformer.h):
            b.mlp.expert_bias.copy_(torch.tensor([0.2, -0.3, 0.1, -0.1]) * (i + 1))
            if i > 0:
                b.attn.v_lambda.fill_(0.3 + 0.1 * i)
    idx = torch.randint(0, VOCAB, (2, 12))
    tgt = torch.randint(0, VOCAB, (2, 12))

    for mode in (False, True):  # eval and train (dropout=0)
        model.train(mode)
        for r in (1, 2, 4):
            for bptt in (None, 2):
                logits_prod, loss_prod = model(idx, tgt, loop_r=r, loop_bptt=bptt)
                logits_ref, loss_ref = prototype_reference_forward(model, idx, tgt, r, bptt)
                assert torch.equal(logits_prod, logits_ref)
                assert torch.equal(loss_prod, loss_ref)


def test_loop_add_truncated_bptt_grads_and_v1_passthrough():
    """With r=4, bptt=2: h.requires_grad before each loop is [True, False, False, True], prelude and
    inj_norm weights get non-zero grads, and every recurrent/coda block receives block 0's exact v1."""
    torch.manual_seed(11)
    model = tiny_looped_moe().train()
    captured = {"v1_b0": None, "v1_seen": []}

    def hook_b0(mod, inp, out):
        captured["v1_b0"] = out[1]

    def hook_other(mod, inp, kwargs):
        captured["v1_seen"].append(kwargs["v1"])

    handles = [model.transformer.h[0].attn.register_forward_hook(hook_b0)]
    for b in model.transformer.h[1:]:
        handles.append(b.attn.register_forward_pre_hook(hook_other, with_kwargs=True))

    model._debug_h_req_grad = []
    idx = torch.randint(0, VOCAB, (2, 12))
    tgt = torch.randint(0, VOCAB, (2, 12))
    _, loss = model(idx, tgt, loop_r=4, loop_bptt=2)
    loss.backward()
    for h in handles:
        h.remove()

    assert model._debug_h_req_grad == [True, False, False, True]
    model._debug_h_req_grad = None

    # 2 recurrent blocks x 4 loops + 1 coda block = 9 calls after prelude
    assert captured["v1_b0"] is not None and len(captured["v1_seen"]) == 9
    assert all(v is captured["v1_b0"] for v in captured["v1_seen"])

    prelude_grad = sum(p.grad.abs().sum().item() for p in model.transformer.h[0].parameters() if p.grad is not None)
    assert prelude_grad > 0.0
    assert model.transformer.inj_norm.weight.grad is not None
    assert model.transformer.inj_norm.weight.grad.abs().sum().item() > 0.0


def test_loop_add_moe_load_accumulates_recurrent_calls_and_updates_bias():
    """expert_load has n_layer rows: prelude/coda rows sum N*k, recurrent rows sum r*N*k; update_expert_bias works."""
    import train

    torch.manual_seed(3)
    model = tiny_looped_moe(n_layer=5, loop_prelude=1, loop_recur=3, loop_coda=1).train()
    B, T = 2, 12
    N, k = B * T, model.config.n_expert_active
    idx = torch.randint(0, VOCAB, (B, T))
    for r in (1, 3, 4):
        _, _, aux = model(idx, idx, return_aux=True, loop_r=r, loop_bptt=2)
        load = aux["expert_load"]
        assert load.shape == (5, model.config.n_expert)
        assert load[0].sum().item() == pytest.approx(N * k)          # prelude
        for u in (1, 2, 3):
            assert load[u].sum().item() == pytest.approx(r * N * k)  # recurrent (summed over r calls)
        assert load[4].sum().item() == pytest.approx(N * k)          # coda

    before = [b.mlp.expert_bias.clone() for b in model.transformer.h]
    train.update_expert_bias(model, load, rate=0.01, ddp=False)
    for i, b in enumerate(model.transformer.h):
        expected = before[i] + 0.01 * torch.sign(load[i].mean() - load[i])
        torch.testing.assert_close(b.mlp.expert_bias, expected)


def test_loop_add_kv_cache_generate_matches_uncached_and_num_kv_layers():
    """GPT.generate with KVCache matches uncached greedy generation for loop='add' at r=2 (including past block_size)."""
    torch.manual_seed(5)
    model = tiny_looped_moe(block_size=12, loop_r_infer=2).eval()
    assert model.num_kv_layers() == 1 + 2 * 2 + 1 == 6
    assert model.num_kv_layers(4) == 1 + 2 * 4 + 1 == 10
    with torch.no_grad():
        model.transformer.inj_norm.weight.normal_(mean=1.0, std=0.2)
        for i, b in enumerate(model.transformer.h):
            b.mlp.expert_bias.copy_(torch.tensor([0.3, -0.2, 0.1, -0.4]) * (i + 1))
            if i > 0:
                b.attn.v_lambda.fill_(0.25 + 0.15 * i)

    prompt = torch.randint(0, VOCAB, (2, 5))
    cached = model.generate(prompt, 16, top_k=1, use_cache=True)
    uncached = model.generate(prompt, 16, top_k=1, use_cache=False)
    assert torch.equal(cached, uncached)


def test_loop_add_estimate_mfu_and_validation():
    """estimate_mfu accounts for grad passes (6N+12HQT) vs no-grad passes (2N+4HQT); invalid loop configs raise."""
    model = tiny_looped_moe(n_layer=4, loop_prelude=1, loop_recur=2, loop_coda=1)
    m_r1 = model.estimate_mfu(4, 0.5, loop_r=1, loop_bptt=2)
    m_r2 = model.estimate_mfu(4, 0.5, loop_r=2, loop_bptt=2)
    m_r4_bptt2 = model.estimate_mfu(4, 0.5, loop_r=4, loop_bptt=2)
    m_r4_full = model.estimate_mfu(4, 0.5, loop_r=4, loop_bptt=None)
    assert m_r1 < m_r2 < m_r4_bptt2 < m_r4_full

    with pytest.raises(ValueError, match="unknown loop"):
        GPT(GPTConfig(loop="cat", n_layer=4, loop_prelude=1, loop_recur=2, loop_coda=1))
    with pytest.raises(ValueError, match="must equal n_layer"):
        GPT(GPTConfig(loop="add", n_layer=4, loop_prelude=1, loop_recur=1, loop_coda=1))
    with pytest.raises(ValueError, match="loop_recur"):
        GPT(GPTConfig(loop="add", n_layer=4, loop_prelude=2, loop_recur=0, loop_coda=2))
    with pytest.raises(ValueError, match="loop_r_infer"):
        GPT(GPTConfig(loop="add", n_layer=4, loop_prelude=1, loop_recur=2, loop_coda=1, loop_r_infer=0))


# ---------------------------------------------------------------- Dense first MoE layers, logit centring & bias centring


def test_moe_dense_layers_architecture_buffers_and_expert_load():
    """moe_dense_layers=1 makes block 0 a dense SwiGLUMLP with default dense hidden size, keeps blocks 1..
    as MoEMLP with n_layer-1 expert_bias buffers, and aligns expert_load row j to block j+1 in both
    plain and looped models."""
    from model import SwiGLUMLP

    # 1. non-looped (n_layer=4, moe_dense_layers=1)
    n_embd = 32
    expected_hidden = 64 * math.ceil(8 * n_embd / 3 / 64)
    cfg_plain = GPTConfig(
        block_size=16, vocab_size=VOCAB, n_layer=4, n_head=2, n_embd=n_embd,
        norm="rmsnorm", mlp="moe", pos_emb="rope", n_expert=4, n_expert_active=2,
        moe_shared_experts=1, moe_balance="aux_free", moe_router="sigmoid",
        moe_dense_layers=1, moe_router_center=True,
    )
    m_plain = GPT(cfg_plain)
    assert isinstance(m_plain.transformer.h[0].mlp, SwiGLUMLP)
    assert not m_plain.transformer.h[0].is_moe
    assert m_plain.transformer.h[0].mlp.c_proj.weight.shape == (n_embd, expected_hidden)
    for b in m_plain.transformer.h[1:]:
        assert isinstance(b.mlp, MoEMLP) and b.is_moe
    bias_keys = [k for k in m_plain.state_dict() if "expert_bias" in k]
    assert len(bias_keys) == 3 and not any(".h.0." in k for k in bias_keys)

    B, T = 2, 10
    N, k = B * T, 2
    idx = torch.randint(0, VOCAB, (B, T))
    _, _, aux_plain = m_plain(idx, idx, return_aux=True)
    assert aux_plain["expert_load"].shape == (3, 4)
    for j in range(3):
        assert aux_plain["expert_load"][j].sum().item() == pytest.approx(N * k)

    # 2. looped (n_layer=5: prelude 2 / recur 2 / coda 1, moe_dense_layers=1 -> block 0 dense,
    #    block 1 prelude MoE, blocks 2-3 recurrent MoE, block 4 coda MoE)
    m_loop = tiny_looped_moe(
        n_layer=5, loop_prelude=2, loop_recur=2, loop_coda=1,
        moe_dense_layers=1, moe_router_center=True,
    )
    assert not m_loop.transformer.h[0].is_moe
    assert all(b.is_moe for b in m_loop.transformer.h[1:])
    assert len([k for k in m_loop.state_dict() if "expert_bias" in k]) == 4
    r = 3
    _, _, aux_loop = m_loop(idx, idx, return_aux=True, loop_r=r, loop_bptt=2)
    load = aux_loop["expert_load"]
    assert load.shape == (4, 4)
    # row 0 = block 1 (prelude MoE, 1 call), rows 1-2 = blocks 2-3 (recurrent, r calls), row 3 = block 4 (coda, 1 call)
    assert load[0].sum().item() == pytest.approx(N * k)
    assert load[1].sum().item() == pytest.approx(r * N * k)
    assert load[2].sum().item() == pytest.approx(r * N * k)
    assert load[3].sum().item() == pytest.approx(N * k)


def test_moe_dense_layers_and_router_center_validation():
    """Invalid moe_dense_layers and moe_router_center combinations raise clear ValueErrors."""
    base = dict(block_size=16, vocab_size=VOCAB, n_layer=4, n_head=2, n_embd=32,
                norm="rmsnorm", mlp="moe", pos_emb="rope", moe_balance="aux_free", moe_router="sigmoid")
    with pytest.raises(ValueError, match="moe_dense_layers"):
        GPT(GPTConfig(**base, moe_dense_layers=4))
    with pytest.raises(ValueError, match="moe_dense_layers"):
        GPT(GPTConfig(**base, moe_dense_layers=-1))
    with pytest.raises(ValueError, match="requires mlp='moe'"):
        GPT(GPTConfig(block_size=16, vocab_size=VOCAB, n_layer=4, n_head=2, n_embd=32,
                      mlp="swiglu", moe_dense_layers=1))
    with pytest.raises(ValueError, match="loop_prelude"):
        GPT(GPTConfig(**base, loop="add", loop_prelude=1, loop_recur=2, loop_coda=1, moe_dense_layers=2))
    with pytest.raises(ValueError, match="moe_router_center"):
        GPT(GPTConfig(block_size=16, vocab_size=VOCAB, n_layer=4, n_head=2, n_embd=32,
                      mlp="moe", moe_balance="aux_free", moe_router="softmax", moe_router_center=True))
    with pytest.raises(ValueError, match="moe_aux_sigmoid_p"):
        GPT(GPTConfig(block_size=16, vocab_size=VOCAB, n_layer=4, n_head=2, n_embd=32,
                      mlp="moe", moe_balance="aux_free", moe_router="softmax", moe_aux_sigmoid_p=True))
    with pytest.raises(ValueError, match="moe_aux_sigmoid_p"):
        GPT(GPTConfig(block_size=16, vocab_size=VOCAB, n_layer=4, n_head=2, n_embd=32,
                      mlp="swiglu", moe_aux_sigmoid_p=True))


def test_moe_aux_sigmoid_p_lb_loss_and_router_gradient():
    """With moe_aux_sigmoid_p=True, lb_loss equals E * sum(f * P) using normalised sigmoid scores
    P = mean(s / (sum(s) + 1e-9)), differs from moe_aux_sigmoid_p=False (softmax P), and with
    moe_aux_loss_coef=1e-3 produces non-zero gradients on every MoE router weight from aux_loss alone."""
    torch.manual_seed(23)
    kw = dict(
        n_embd=16, mlp="moe", n_expert=6, n_expert_active=2,
        moe_shared_experts=1, moe_balance="aux_free", moe_router="sigmoid",
        moe_router_center=True, capacity_factor=100.0,
    )
    mlp_sig = MoEMLP(GPTConfig(**kw, moe_aux_sigmoid_p=True)).train()
    mlp_sm = MoEMLP(GPTConfig(**kw, moe_aux_sigmoid_p=False)).train()
    mlp_sm.load_state_dict(mlp_sig.state_dict())
    with torch.no_grad():
        torch.nn.init.normal_(mlp_sig.router.weight, std=0.8)
        mlp_sm.router.weight.copy_(mlp_sig.router.weight)
        bias = torch.tensor([0.2, -0.15, 0.05, -0.1, 0.1, -0.1])
        mlp_sig.expert_bias.copy_(bias)
        mlp_sm.expert_bias.copy_(bias)

    x = torch.randn(2, 8, 16)
    _, (lb_sig, _, _, load_sig) = mlp_sig(x)
    _, (lb_sm, _, _, load_sm) = mlp_sm(x)
    assert torch.equal(load_sig, load_sm)

    # hand-compute expected lb_loss for both modes
    xf = x.reshape(-1, 16)
    z = F.linear(xf.float(), mlp_sig.router.weight.float())
    z = z - z.mean(dim=-1, keepdim=True)
    s = torch.sigmoid(z)
    f = load_sig / (xf.size(0) * 2)
    P_sig = (s / (s.sum(dim=-1, keepdim=True) + 1e-9)).mean(dim=0)
    P_sm = z.softmax(dim=-1).mean(dim=0)
    expected_sig = 6 * (f * P_sig).sum()
    expected_sm = 6 * (f * P_sm).sum()

    torch.testing.assert_close(lb_sig, expected_sig, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(lb_sm, expected_sm, atol=1e-6, rtol=1e-6)
    assert abs(lb_sig.item() - lb_sm.item()) > 1e-4

    # full model with moe_aux_loss_coef=1e-3, moe_z_loss_coef=0.0: aux_loss alone gives router grads
    cfg = GPTConfig(
        block_size=16, vocab_size=VOCAB, n_layer=4, n_head=2, n_embd=32,
        dropout=0.0, norm="rmsnorm", mlp="moe", pos_emb="rope",
        n_expert=4, n_expert_active=2, moe_shared_experts=1,
        moe_balance="aux_free", moe_router="sigmoid",
        moe_dense_layers=1, moe_router_center=True, moe_aux_sigmoid_p=True,
        moe_aux_loss_coef=1e-3, moe_z_loss_coef=0.0,
    )
    model = GPT(cfg).train()
    idx = torch.randint(0, VOCAB, (2, 16))
    _, _, aux = model(idx, idx, return_aux=True)
    assert aux["aux_loss"].requires_grad and aux["aux_loss"].item() > 0.0
    aux["aux_loss"].backward()
    for i, b in enumerate(model.transformer.h):
        if b.is_moe:
            assert b.mlp.router.weight.grad is not None
            assert b.mlp.router.weight.grad.abs().sum().item() > 0.0, f"block {i} router grad is zero"


def test_moe_router_center_is_invariant_to_per_token_constant_logit_shift():
    """With moe_router_center=True, adding any per-token constant to all router logits leaves
    selection (top_i), mixing weights (top_w), and output y identical."""
    torch.manual_seed(9)
    cfg = GPTConfig(
        n_embd=16, mlp="moe", n_expert=6, n_expert_active=2,
        moe_shared_experts=1, moe_balance="aux_free", moe_router="sigmoid",
        moe_router_center=True, capacity_factor=100.0,
    )
    mlp = MoEMLP(cfg).eval()
    with torch.no_grad():
        torch.nn.init.normal_(mlp.router.weight, std=0.5)
        torch.nn.init.normal_(mlp.c_fc.weight, std=0.2)
        torch.nn.init.normal_(mlp.c_proj.weight, std=0.2)
        mlp.expert_bias.copy_(torch.tensor([0.1, -0.2, 0.05, -0.05, 0.15, -0.05]))

    x = torch.randn(2, 6, 16)
    with torch.no_grad():
        y_base, (_, _, _, load_base) = mlp(x)

    # shift every router row by the same vector u (adds x @ u identically to all E logits of each token)
    u = torch.randn(16) * 2.5
    with torch.no_grad():
        mlp.router.weight.add_(u.unsqueeze(0))
        y_shifted, (_, _, _, load_shifted) = mlp(x)

    assert torch.equal(load_base, load_shifted)
    torch.testing.assert_close(y_base, y_shifted, atol=1e-5, rtol=1e-5)


def test_update_expert_bias_with_dense_layer0_and_bias_centering():
    """With dense block 0, skewed row 0 only updates block 1; moe_bias_center keeps each layer's bias
    mean at 0 while giving identical topk(scores + bias) picks."""
    import train

    model = tiny_looped_moe(
        n_layer=4, loop_prelude=1, loop_recur=2, loop_coda=1,
        moe_dense_layers=1, moe_router_center=True,
    )
    # 3 MoE blocks: blocks 1, 2, 3. Skew ONLY row 0 (block 1); rows 1 & 2 are perfectly balanced.
    loads = torch.tensor([
        [100.0, 20.0, 20.0, 20.0],
        [40.0, 40.0, 40.0, 40.0],
        [40.0, 40.0, 40.0, 40.0],
    ])
    train.update_expert_bias(model, loads, rate=0.003, ddp=False, center=False)
    assert model.transformer.h[1].mlp.expert_bias.abs().sum() > 0
    assert torch.equal(model.transformer.h[2].mlp.expert_bias, torch.zeros(4))
    assert torch.equal(model.transformer.h[3].mlp.expert_bias, torch.zeros(4))

    # compare centered vs uncentered update: bias mean == 0 and topk picks are identical
    m_un = tiny_looped_moe(n_layer=4, loop_prelude=1, loop_recur=2, loop_coda=1, moe_dense_layers=1)
    m_ce = tiny_looped_moe(n_layer=4, loop_prelude=1, loop_recur=2, loop_coda=1, moe_dense_layers=1)
    m_ce.load_state_dict(m_un.state_dict())
    rng_loads = torch.tensor([
        [90.0, 10.0, 10.0, 10.0],
        [10.0, 80.0, 20.0, 10.0],
        [60.0, 50.0, 5.0, 5.0],
    ])
    for _ in range(5):
        train.update_expert_bias(m_un, rng_loads, rate=0.003, ddp=False, center=False)
        train.update_expert_bias(m_ce, rng_loads, rate=0.003, ddp=False, center=True)

    scores = torch.sigmoid(torch.randn(32, 4))
    for i in (1, 2, 3):
        b_un = m_un.transformer.h[i].mlp.expert_bias
        b_ce = m_ce.transformer.h[i].mlp.expert_bias
        assert abs(b_ce.mean().item()) < 1e-6
        assert torch.equal((scores + b_un).topk(2, dim=-1).indices, (scores + b_ce).topk(2, dim=-1).indices)


def test_drop_per_block_matches_hand_count_and_averages_to_drop_frac():
    """aux['drop_per_block'] has n_moe_blocks entries, matches a hand count of choice-major capacity
    drops per MoE block, and averages to aux['drop_frac'] when loop='none'."""
    torch.manual_seed(17)
    # 1. loop='none', moe_dense_layers=1 -> 3 MoE blocks (blocks 1, 2, 3), tight capacity_factor=0.5
    cfg_plain = GPTConfig(
        block_size=16, vocab_size=VOCAB, n_layer=4, n_head=2, n_embd=32,
        dropout=0.0, norm="rmsnorm", mlp="moe", pos_emb="rope",
        n_expert=4, n_expert_active=2, moe_shared_experts=1,
        capacity_factor=0.5, moe_balance="aux_free", moe_router="sigmoid",
        moe_dense_layers=1, moe_router_center=True,
    )
    m_plain = GPT(cfg_plain).train()
    # skew block 1's bias so it drops heavily while blocks 2 & 3 drop differently
    with torch.no_grad():
        m_plain.transformer.h[1].mlp.expert_bias.copy_(torch.tensor([5.0, -2.0, -2.0, -1.0]))
        m_plain.transformer.h[2].mlp.expert_bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0]))
        m_plain.transformer.h[3].mlp.expert_bias.copy_(torch.tensor([0.0, 3.0, -1.5, -1.5]))

    # capture MoE inputs via pre-hooks to compute exact hand-counted drop_frac per block
    hand_drops = {}
    handles = []

    def _make_hook(b_idx, mlp):
        def _hook(_mod, args):
            x = args[0]
            B, T, C = x.shape
            N, E, k = B * T, mlp.n_expert, mlp.top_k
            z = F.linear(x.reshape(N, C).float(), mlp.router.weight.float())
            z = z - z.mean(dim=-1, keepdim=True)
            s = torch.sigmoid(z)
            _, top_i = (s + mlp.expert_bias.float()).topk(k, dim=-1)
            cap = min(N, math.ceil(mlp.capacity_factor * N * k / E))
            onehot = F.one_hot(top_i.t().reshape(-1), E)
            pos = (onehot.cumsum(dim=0) * onehot).sum(dim=-1) - 1
            pos = pos.view(k, N).t()
            df = (pos >= cap).float().mean().item()
            hand_drops.setdefault(b_idx, []).append(df)
        return _hook

    for i, b in enumerate(m_plain.transformer.h):
        if b.is_moe:
            handles.append(b.mlp.register_forward_pre_hook(_make_hook(i, b.mlp)))
    idx = torch.randint(0, VOCAB, (2, 16))
    try:
        _, _, aux = m_plain(idx, idx, return_aux=True)
    finally:
        for h in handles:
            h.remove()

    dpb = aux["drop_per_block"]
    assert dpb.shape == (3,)
    expected = torch.tensor([hand_drops[i][0] for i in (1, 2, 3)])
    torch.testing.assert_close(dpb, expected, atol=1e-6, rtol=1e-6)
    # when every block is called once (loop='none'), drop_per_block.mean() == drop_frac
    torch.testing.assert_close(dpb.mean(), aux["drop_frac"], atol=1e-6, rtol=1e-6)

    # 2. loop='add' (n_layer=5, prelude 2 / recur 2 / coda 1, moe_dense_layers=1 -> 4 MoE blocks)
    m_loop = tiny_looped_moe(
        n_layer=5, loop_prelude=2, loop_recur=2, loop_coda=1,
        moe_dense_layers=1, moe_router_center=True, capacity_factor=0.5,
    ).train()
    hand_drops.clear()
    handles = []
    for i, b in enumerate(m_loop.transformer.h):
        if b.is_moe:
            handles.append(b.mlp.register_forward_pre_hook(_make_hook(i, b.mlp)))
    try:
        _, _, aux_l = m_loop(idx, idx, return_aux=True, loop_r=3, loop_bptt=2)
    finally:
        for h in handles:
            h.remove()

    dpb_l = aux_l["drop_per_block"]
    assert dpb_l.shape == (4,)
    expected_l = torch.tensor([sum(hand_drops[i]) / len(hand_drops[i]) for i in (1, 2, 3, 4)])
    torch.testing.assert_close(dpb_l, expected_l, atol=1e-6, rtol=1e-6)

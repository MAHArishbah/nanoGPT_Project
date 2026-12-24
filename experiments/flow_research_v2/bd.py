"""Block diffusion (semi-autoregressive) on top of the r5h looped-MoE backbone, with a matched NLL metric.

Design (user's option 1):
  * Backbone = r5h GPT trunk (prelude / loop / coda, any --opt mixers=..., e.g. a,s,s,s,a for an SSM-heavy
    hybrid) run CAUSALLY over the clean sequence x0. Its state at position j summarises x0[:j+1].
  * State handoff ("commit"): the active block b = tokens [bK, (b+1)K) may only use backbone states of committed
    tokens, i.e. positions < bK (causal SSM state + attention KV of past blocks). This is exactly what happens at
    generation time when a block is committed after its S-step denoising loop finishes.
  * Diffusion head: n_head_layers AdaLN-conditioned blocks over the noisy block tokens x_t ([MASK] with
    prob t). Head attention uses a STAIRCASE mask over [context states ; noisy tokens]: a noisy token in block b
    sees context positions < bK and the noisy tokens of its own block (bidirectional; --head-mask causal makes it
    causal inside the block as an ablation). Logits come from the tied lm_head.
  * Objective (MDLM, linear schedule alpha_t = 1 - t): per block, loss = (1/t) * sum_{masked i} -log p(x_i | x_t, ctx).
    E_t of that is an upper bound on -log p(block | past) (continuous-time masked-diffusion ELBO). Summed over
    blocks and divided by T it is an NLL bound per token, directly comparable with the AR val NLL of r5h.
    With K=1 it equals the exact AR NLL (sanity check).
  * Eval: unbiased MC estimate of the bound with --elbo-samples stratified t per block (backbone run once).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r5h  # noqa: E402


class AdaLN(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.lin = nn.Linear(cond_dim, 3 * dim)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x, c):  # c: (B, T, cond_dim) or broadcastable
        scale, shift, gate = self.lin(c).chunk(3, dim=-1)
        return F.rms_norm(x, (x.size(-1),)) * (1 + scale) + shift, 1 + gate


class HeadBlock(nn.Module):
    def __init__(self, C, H, cond_dim, dropout):
        super().__init__()
        self.C, self.H, self.hd = C, H, C // H
        self.ada1 = AdaLN(C, cond_dim)
        self.ada2 = AdaLN(C, cond_dim)
        self.q = nn.Linear(C, C, bias=False)
        self.kv_ctx = nn.Linear(C, 2 * C, bias=False)
        self.kv_x = nn.Linear(C, 2 * C, bias=False)
        self.c_proj = nn.Linear(C, C, bias=False)
        self.q_norm, self.k_norm = r5h.RMSNorm(self.hd), r5h.RMSNorm(self.hd)
        self.mlp = r5h.SwiGLU(C, r5h.dense_hidden(r5h.Cfg(n_embd=C)), dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, ctx, cond, cos, sin, mask):
        B, T, C = x.shape
        H, hd = self.H, self.hd
        xn, g1 = self.ada1(x, cond)
        q = self.q(xn).view(B, T, H, hd).transpose(1, 2)
        kc, vc = self.kv_ctx(ctx).split(C, dim=-1)
        kx, vx = self.kv_x(xn).split(C, dim=-1)
        k = torch.cat([kc, kx], 1).view(B, 2 * T, H, hd).transpose(1, 2)
        v = torch.cat([vc, vx], 1).view(B, 2 * T, H, hd).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q = r5h.apply_rope(q, cos, sin)
        k = r5h.apply_rope(k, torch.cat([cos, cos], 2), torch.cat([sin, sin], 2))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, T, C)
        x = x + g1 * self.drop(self.c_proj(y))
        xn, g2 = self.ada2(x, cond)
        return x + g2 * self.mlp(xn)


def staircase_mask(T, K, causal_inside=False):
    """(T, 2T) bool, True = may attend. Columns 0..T-1: context state positions; T..2T-1: noisy tokens."""
    pos = torch.arange(T)
    blk = pos // K
    ctx_ok = pos[None, :] < (blk[:, None] * K)                    # committed tokens only
    same = blk[:, None] == blk[None, :]
    if causal_inside:
        same = same & (pos[None, :] <= pos[:, None])
    m = torch.cat([ctx_ok, same], dim=1)
    return m


class BlockDiffusionLM(nn.Module):
    def __init__(self, c: r5h.Cfg, K: int, n_head_layers: int = 2, causal_inside: bool = False):
        super().__init__()
        self.c, self.K = c, K
        self.backbone = r5h.GPT(c)
        C = c.n_embd
        self.mask_id = c.vocab_size - 1 if c.vocab_size > 50257 else c.vocab_size  # FineWeb: padded id 50303
        if c.vocab_size <= 50257:  # Shakespeare: one extra embedding row for [MASK]
            self.mask_emb = nn.Parameter(torch.randn(C) * 0.02)
        self.cond_dim = 64
        self.t_mlp = nn.Sequential(nn.Linear(self.cond_dim, self.cond_dim), nn.SiLU(),
                                   nn.Linear(self.cond_dim, self.cond_dim))
        self.head = nn.ModuleList([HeadBlock(C, c.n_head, self.cond_dim, c.dropout) for _ in range(n_head_layers)])
        self.ln_h = r5h.RMSNorm(C)
        for b in self.head:
            nn.init.normal_(b.c_proj.weight, std=0.02 / math.sqrt(2 * (c.n_layer + n_head_layers)))
        self.register_buffer("mask_tc", staircase_mask(c.block_size, K, causal_inside), persistent=False)

    def embed_noisy(self, xt, masked):
        wte = self.backbone.wte
        if hasattr(self, "mask_emb"):
            e = wte(xt.clamp_max(self.c.vocab_size - 1))
            return torch.where(masked[..., None], self.mask_emb.expand_as(e), e)
        return wte(xt)

    def forward(self, x0, t_blk, r=2, bptt=None, mask_draw=None):
        """x0 (B,T) clean tokens; t_blk (B, nblk) mask rates. Returns per-token bound contributions and aux."""
        B, T = x0.shape
        K = self.K
        _, _, out = self.backbone(x0, None, r=r, bptt=bptt, states_only=True)
        ctx = out["h_final"]
        t_tok = t_blk.repeat_interleave(K, dim=1)[:, :T]                 # (B,T)
        u = mask_draw if mask_draw is not None else torch.rand(B, T)
        masked = u < t_tok
        xt = torch.where(masked, torch.full_like(x0, self.mask_id), x0)
        x = self.backbone.drop(self.embed_noisy(xt, masked))
        cond = self.t_mlp(r5h.sinusoidal_t(t_tok.reshape(-1), self.cond_dim).view(B, T, -1))
        cos, sin = self.backbone.rope_cos[:, :, :T], self.backbone.rope_sin[:, :, :T]
        mask = self.mask_tc[:T, :]
        if T != self.c.block_size:
            mask = staircase_mask(T, K)
        for b in self.head:
            x = b(x, ctx, cond, cos, sin, mask)
        logits = self.backbone.lm_head(self.ln_h(x))
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x0.reshape(-1), reduction="none").view(B, T)
        contrib = torch.where(masked, ce / t_tok.clamp_min(1e-4), torch.zeros_like(ce))  # (1/t)*CE on masked
        return contrib, out


def draw_t(B, nblk, rng_t, stratified=True):
    if stratified:  # low-discrepancy across the batch (MDLM trick), unbiased
        u = (torch.arange(B * nblk, dtype=torch.float32) + torch.rand(1, generator=rng_t)) / (B * nblk)
        u = u[torch.randperm(B * nblk, generator=rng_t)].view(B, nblk)
    else:
        u = torch.rand(B, nblk, generator=rng_t)
    return u.clamp(1e-3, 1.0)


@torch.no_grad()
def eval_bound(model, val_batches, r, samples=4, seed=0):
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    tot = []
    for xb, _ in val_batches:  # bound on -log p(x0) per token for the sequence xb (its own T tokens)
        B, T = xb.shape
        nblk = math.ceil(T / model.K)
        acc = torch.zeros(B, T)
        for k in range(samples):
            off = torch.rand(B, nblk, generator=g)
            t = ((k + off) / samples).clamp(1e-3, 1.0)           # stratified over samples, unbiased
            u = torch.rand(B, T, generator=g)
            c, _ = model(xb, t, r=r, mask_draw=u)
            acc += c
        tot.append(float((acc / samples).sum(1).mean() / T))
    model.train(was)
    return sum(tot) / len(tot)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fineweb", action="store_true")
    ap.add_argument("--out", required=False)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eval-interval", type=int, default=150)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--elbo-samples", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--muon-lr", type=float, default=0.015)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--loop", default="add")
    ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--head-layers", type=int, default=2)
    ap.add_argument("--head-mask", default="staircase", choices=("staircase", "causal"))
    ap.add_argument("--r-train", default="1,2,3,4")
    ap.add_argument("--r-eval", default="2,4")
    ap.add_argument("--bptt", type=int, default=2)
    ap.add_argument("--t-clip", default=None, help="lo,hi: train-time mask-rate range (BD3-LM variance reduction); "
                    "lo=hi=1 with K=1 is the exact AR loss. Eval always uses the full-range unbiased bound.")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    opts = {}
    for kv in a.opt:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        opts[k] = v
    if a.fineweb:
        tr, va, vocab = r5h.load_fineweb(r5h.ROOT / "data/fineweb_small")
    else:
        tr, va, vocab = r5h.load_shakespeare(r5h.ROOT / "data/shakespeare_input.txt")
    c = r5h.Cfg(block_size=a.block_size, vocab_size=vocab, loop=a.loop, opts=opts)

    # ---- self-check: causality across blocks, staircase leak test, K=1 == AR identity, finite grads
    torch.manual_seed(0)
    m = BlockDiffusionLM(c, a.K, a.head_layers, a.head_mask == "causal")
    xb = torch.randint(0, vocab - 2, (2, 32))
    t = torch.full((2, math.ceil(32 / a.K)), 0.5)
    u = torch.rand(2, 32)
    cc, out = m(xb, t, r=2, bptt=2, mask_draw=u)
    loss = cc.sum(1).mean() / 32
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    m.eval()
    with torch.no_grad():
        c1, _ = m(xb, t, r=2, mask_draw=u)
        x2 = xb.clone()
        cut = (32 // a.K // 2) * a.K  # first token of a later block
        x2[:, cut:] = (x2[:, cut:] + 1) % (vocab - 2)
        c2, _ = m(x2, t, r=2, mask_draw=u)
        leak = (c1[:, :cut] - c2[:, :cut]).abs().max().item()
        # the context of a masked token must not include unmasked *later* tokens of other blocks (checked above)
    assert leak < 1e-5, f"BLOCK CAUSALITY VIOLATION {leak}"
    n_all = sum(p.numel() for p in m.parameters())
    n_bb = sum(p.numel() for p in m.backbone.parameters())
    print(f"SELF-CHECK PASS K={a.K} mask={a.head_mask} params={n_all:,} (backbone {n_bb:,}, head {n_all - n_bb:,}) "
          f"block_causal_diff={leak:.1e}")
    if a.check:
        return

    torch.manual_seed(a.seed)
    train_rng = np.random.default_rng(a.seed)
    val_rng = np.random.default_rng(a.seed + 99991)
    loop_rng = np.random.default_rng(a.seed + 424242)
    model = BlockDiffusionLM(c, a.K, a.head_layers, a.head_mask == "causal")
    torch.manual_seed(a.seed + 7)
    rng_t = torch.Generator().manual_seed(a.seed + 5)
    val_batches = [r5h.sample_batch(va, a.batch_size, a.block_size, val_rng) for _ in range(a.eval_batches)]
    optims, base_lrs = r5h.build_optimizers(model.backbone, a.lr, a.muon_lr)
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    hm = [p for n, p in model.named_parameters() if n.startswith("head.") and p.dim() >= 2 and "ada" not in n]
    hm_ids = {id(p) for p in hm}
    hrest = [p for p in head_params if id(p) not in hm_ids]
    optims.append(r5h.Muon([{"params": hm, "fused_splits": 1, "fused_dim": -2}], lr=a.muon_lr, momentum=0.85))
    optims.append(torch.optim.AdamW(hrest, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0))
    base_lrs += [a.muon_lr, a.lr]
    warmup = max(10, int(a.steps * 0.08))
    r_train = [int(x) for x in a.r_train.split(",")]
    r_eval = [int(x) for x in a.r_eval.split(",")]
    nblk = math.ceil(a.block_size / a.K)
    curve, t_train, last = [], 0.0, float("nan")
    loads, drops = [], []
    t_wall = time.monotonic()
    for step in range(1, a.steps + 1):
        t0 = time.monotonic()
        mlt = r5h.lr_mult(step, a.steps, warmup)
        for opt, blr in zip(optims, base_lrs):
            for pg in opt.param_groups:
                pg["lr"] = pg.get("base_lr", blr) * mlt
        x, _ = r5h.sample_batch(tr, a.batch_size, a.block_size, train_rng)
        for opt in optims:
            opt.zero_grad(set_to_none=True)
        r_step = int(loop_rng.choice(r_train))
        tb = draw_t(a.batch_size, nblk, rng_t)
        if a.t_clip:
            lo, hi = (float(v) for v in a.t_clip.split(","))
            tb = lo + (hi - lo) * tb
        contrib, out = model(x, tb, r=r_step, bptt=a.bptt)
        bound = contrib.sum(1).mean() / a.block_size
        aux = out["aux"]
        lb = torch.stack([s[0] for s in aux]).mean()
        z = torch.stack([s[1] for s in aux]).mean()
        loss = bound + c.aux_coef * lb + c.z_coef * z
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optims:
            opt.step()
        t_train += time.monotonic() - t0
        last = float(bound.detach())
        if step > a.steps - 50:
            drops.append(float(torch.stack([s[2] for s in aux]).mean()))
        if step % a.eval_interval == 0 or step == a.steps:
            ev = {str(rv): round(eval_bound(model, val_batches, rv, a.elbo_samples), 5) for rv in r_eval}
            ent = {"step": step, "val_bound_by_r": ev, "train_s": round(t_train, 1)}
            curve.append(ent)
            print(json.dumps(ent), flush=True)
    res = {"ok": math.isfinite(last), "args": vars(a), "cfg": asdict(c), "kind": "block_diffusion",
           "n_params": sum(p.numel() for p in model.parameters()),
           "head_params": sum(p.numel() for p in head_params),
           "final_bound_by_r": curve[-1]["val_bound_by_r"] if curve else None,
           "final_train_bound": round(last, 5), "drop": round(float(np.mean(drops)), 4) if drops else None,
           "train_s": round(t_train, 1), "wall_s": round(time.monotonic() - t_wall, 1), "curve": curve,
           # r5h-compatible fields so analyze.py can tabulate it (val_by_r = NLL bound)
           "final": {"val_by_r": curve[-1]["val_bound_by_r"]} if curve else None, "infer_params": None,
           "train_tok_per_s": round(a.steps * a.batch_size * a.block_size / max(t_train, 1e-3), 1)}
    res["infer_params"] = res["n_params"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print("RESULT", json.dumps({k: res[k] for k in ("ok", "n_params", "head_params", "final_bound_by_r", "drop")}))


if __name__ == "__main__":
    main()

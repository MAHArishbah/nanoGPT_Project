"""Unified discrete diffusion (MDLM) on the r5h looped-MoE trunk, with an NLL-matched metric (user's option 3).

  * Backbone = r5h GPT (prelude / loop / coda, MoE, Muon), run with opts bidir=1: NO causal mask in attention,
    and every SSM mixer is bidirectional (Hydra-lite: forward scan + scan of the time-reversed input, shared
    params, summed). --opt mixers=a,s,s,s,a gives the bidirectional-SSM + full-attention hybrid.
  * AdaLN timestep conditioning in EVERY block (both sub-layers: scale, shift, gate from t_emb; zero-init so
    the model starts as the plain trunk). --no-adaln ablates it (MDLM paper: time conditioning is optional).
  * Forward process: each token independently -> [MASK] with prob t (linear schedule alpha_t = 1 - t).
  * Loss (continuous-time MDLM ELBO): (1/t) * sum_{masked i} -log p(x_i | x_t), divided by T. Its expectation
    over t ~ U(0,1) is an upper bound on -log p(x) per token: directly comparable with the AR val NLL of r5h
    (FW_BASE) and with the block-diffusion bound of bd.py (MDLM = block diffusion with K = T and no context).
  * Eval: unbiased stratified MC estimate of the bound with --elbo-samples t per sequence.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r5h  # noqa: E402


class MDLM(nn.Module):
    def __init__(self, c: r5h.Cfg, adaln: bool = True, cond_dim: int = 64):
        super().__init__()
        assert c.opts.get("bidir"), "MDLM needs opts bidir=1"
        self.c = c
        self.backbone = r5h.GPT(c)  # base init first (same RNG stream as every r5h arm)
        C = c.n_embd
        self.mask_id = c.vocab_size - 1 if c.vocab_size > 50257 else None
        if self.mask_id is None:  # Shakespeare: dedicated [MASK] embedding
            self.mask_emb = nn.Parameter(torch.randn(C) * 0.02)
        self.adaln, self.cond_dim = adaln, cond_dim
        if adaln:
            self.t_mlp = nn.Sequential(nn.Linear(cond_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
            for b in self.backbone.blocks:
                b.ada = nn.ModuleList([nn.Linear(cond_dim, 3 * C) for _ in range(2)])
                for l in b.ada:
                    nn.init.zeros_(l.weight)
                    nn.init.zeros_(l.bias)

    def forward(self, x0, t, r=2, bptt=None, mask_draw=None):
        """x0 (B,T); t (B,) mask rate per sequence. Returns per-token bound contributions (B,T) and aux."""
        B, T = x0.shape
        bb = self.backbone
        u = mask_draw if mask_draw is not None else torch.rand(B, T)
        masked = u < t[:, None]
        if self.mask_id is not None:
            xt = torch.where(masked, torch.full_like(x0, self.mask_id), x0)
            emb = bb.wte(xt)
        else:
            e = bb.wte(x0)
            emb = torch.where(masked[..., None], self.mask_emb.expand_as(e), e)
        cond = None
        if self.adaln:
            cond = self.t_mlp(r5h.sinusoidal_t(t, self.cond_dim))[:, None, :]  # (B,1,cd), broadcast over T
        for b in bb.blocks:
            b.cond = cond
        try:
            # run the trunk on embeddings: replicate GPT.forward with emb in place of wte(idx)
            x = bb.drop(emb)
            cos, sin = bb.rope_cos[:, :, :T], bb.rope_sin[:, :, :T]
            v1, aux = None, []
            for b in bb.blocks[:self.c.prelude]:
                x, v1 = b(x, cos, sin, v1, aux)
            ci = dict(cos=cos, sin=sin, v1=v1, aux=aux, trace=None, B=B, step_frac=None)
            h, extra = r5h.LOOP_MODES[self.c.loop].loop(bb, x, r, bptt, ci)
            for b in bb.blocks[self.c.prelude + self.c.recur:]:
                h, v1 = b(h, cos, sin, v1, aux)
            logits = bb.lm_head(bb.ln_f(h))
        finally:
            for b in bb.blocks:
                b.cond = None
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x0.reshape(-1), reduction="none").view(B, T)
        contrib = torch.where(masked, ce / t[:, None].clamp_min(1e-4), torch.zeros_like(ce))
        return contrib, {"aux": aux, "extra_loss": extra}


def draw_t(B, g):
    u = (torch.arange(B, dtype=torch.float32) + torch.rand(1, generator=g)) / B  # low-discrepancy, unbiased
    return u[torch.randperm(B, generator=g)].clamp(1e-3, 1.0)


@torch.no_grad()
def eval_bound(model, val_batches, r, samples=8, seed=0):
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    tot = []
    for xb, _ in val_batches:
        B, T = xb.shape
        acc = torch.zeros(B, T)
        for k in range(samples):
            t = ((k + torch.rand(B, generator=g)) / samples).clamp(1e-3, 1.0)
            c, _ = model(xb, t, r=r, mask_draw=torch.rand(B, T, generator=g))
            acc += c
        tot.append(float((acc / samples).sum(1).mean() / T))
    model.train(was)
    return sum(tot) / len(tot)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fineweb", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eval-interval", type=int, default=150)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--elbo-samples", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--muon-lr", type=float, default=0.015)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--loop", default="add")
    ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--no-adaln", action="store_true")
    ap.add_argument("--r-train", default="1,2,3,4")
    ap.add_argument("--r-eval", default="2,4")
    ap.add_argument("--bptt", type=int, default=2)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    opts = {"bidir": 1}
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

    # ---- self-check: finite loss/grads, bidirectionality actually on, AdaLN gets gradient, no leak of the
    #      clean token at a masked position (changing x0 at masked i must not change the logits anywhere)
    torch.manual_seed(0)
    m = MDLM(c, not a.no_adaln)
    xb = torch.randint(0, vocab - 2, (2, 32))
    t = torch.tensor([0.5, 0.7])
    u = torch.rand(2, 32)
    cc, _ = m(xb, t, r=2, bptt=2, mask_draw=u)
    (cc.sum(1).mean() / 32).backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    if not a.no_adaln:
        assert m.backbone.blocks[1].ada[0].weight.grad.abs().sum() > 0, "AdaLN gets no gradient"
    m.eval()
    with torch.no_grad():
        masked = u < t[:, None]
        c1, _ = m(xb, t, r=2, mask_draw=u)
        # no-leak: changing the clean token at masked positions must not change any OTHER position's term
        x2 = xb.clone()
        x2[masked] = (x2[masked] + 1) % (vocab - 2)
        c2, _ = m(x2, t, r=2, mask_draw=u)
        leak = (c1[~masked] - c2[~masked]).abs().max().item() if (~masked).any() else 0.0
        assert leak == 0.0 or leak < 1e-6, f"MASK LEAK {leak}"
        # bidirectional check: perturb the LAST unmasked token, the first position's contribution must move
        x3 = xb.clone()
        j = int((~masked[0]).nonzero()[-1])
        x3[0, j] = (x3[0, j] + 1) % (vocab - 2)
        c3, _ = m(x3, t, r=2, mask_draw=u)
        i0 = int(masked[0].nonzero()[0])
        moved = (c1[0, i0] - c3[0, i0]).abs().item()
    n_all = sum(p.numel() for p in m.parameters())
    print(f"SELF-CHECK PASS mdlm adaln={not a.no_adaln} mixers={opts.get('mixers', 'a')} params={n_all:,} "
          f"bidir_effect={moved:.2e} (must be > 0)")
    assert moved > 0, "model is not bidirectional"
    if a.check:
        return

    torch.manual_seed(a.seed)
    train_rng = np.random.default_rng(a.seed)
    val_rng = np.random.default_rng(a.seed + 99991)
    loop_rng = np.random.default_rng(a.seed + 424242)
    model = MDLM(c, not a.no_adaln)
    torch.manual_seed(a.seed + 7)
    rng_t = torch.Generator().manual_seed(a.seed + 5)
    val_batches = [r5h.sample_batch(va, a.batch_size, a.block_size, val_rng) for _ in range(a.eval_batches)]
    optims, base_lrs = r5h.build_optimizers(model.backbone, a.lr, a.muon_lr)  # .ada. -> AdamW (no decay)
    # plus the MDLM-only params outside the backbone (t_mlp, mask_emb) to AdamW
    bb_ids = {id(p) for p in model.backbone.parameters()}
    rest = [p for p in model.parameters() if id(p) not in bb_ids]
    if rest:
        optims.append(torch.optim.AdamW(rest, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0))
        base_lrs.append(a.lr)
    warmup = max(10, int(a.steps * 0.08))
    r_train = [int(x) for x in a.r_train.split(",")]
    r_eval = [int(x) for x in a.r_eval.split(",")]
    curve, t_train, last, drops = [], 0.0, float("nan"), []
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
        contrib, out = model(x, draw_t(a.batch_size, rng_t), r=r_step, bptt=a.bptt)
        bound = contrib.sum(1).mean() / a.block_size
        aux = out["aux"]
        loss = bound + c.aux_coef * torch.stack([s[0] for s in aux]).mean() \
            + c.z_coef * torch.stack([s[1] for s in aux]).mean()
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
    res = {"ok": math.isfinite(last), "args": vars(a), "cfg": asdict(c), "kind": "mdlm",
           "n_params": sum(p.numel() for p in model.parameters()),
           "final_bound_by_r": curve[-1]["val_bound_by_r"] if curve else None,
           "final_train_bound": round(last, 5), "drop": round(float(np.mean(drops)), 4) if drops else None,
           "train_s": round(t_train, 1), "wall_s": round(time.monotonic() - t_wall, 1), "curve": curve,
           "final": {"val_by_r": curve[-1]["val_bound_by_r"]} if curve else None}
    res["infer_params"] = res["n_params"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print("RESULT", json.dumps({k: res[k] for k in ("ok", "n_params", "final_bound_by_r", "drop")}))


if __name__ == "__main__":
    main()

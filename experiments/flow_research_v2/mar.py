"""AR backbone + continuous diffusion/flow head (MAR-style, user's option 2), with an NLL-matched metric.

  * Backbone = r5h GPT trunk run CAUSALLY (any loop / mixers / MoE). Its final state z_j (after ln_f) conditions
    the prediction of token j+1. No softmax head on the backbone.
  * Continuous latent of a token = rms-normalised tied embedding, y = rms_norm(wte[x_{j+1}]), stop-gradient
    (MAR uses frozen tokenizer latents; here the embedding is still learned through the input path and readout).
  * Head = small MLP (MAR's "SimpleMLPAdaLN"): n residual blocks, each AdaLN-modulated (scale, shift, gate) by
    c = z_j + t_emb(tau). Input is the noisy latent x_tau = (1 - tau) eps + tau y (rectified-flow path).
    --param v   : head predicts the velocity  v = y - eps            (flow matching)
    --param eps : head predicts the noise eps; v_hat = (x_tau - eps_hat) / tau   (DDPM-style eps-prediction)
    Loss: MSE on the predicted quantity, --diff-mul taus per token (MAR's diffusion batch multiplier).
  * Readout: p(token | y_hat) = softmax(s * W y_hat), W = tied embedding matrix, s learned. Trained with CE on the
    head's one-step clean estimate y_hat = x_tau + (1 - tau) v_hat (--ce-lam; 0 = pure MAR, CE only trains s).
  * Matched metric: sample M Euler ODE trajectories (S steps) from eps ~ N(0, I) given z_j, then
        NLL_hat = -log( (1/M) sum_m softmax(s W y_hat_m)[x_{j+1}] )
    By Jensen this over-estimates (in expectation) the NLL of the stochastic decoder, so it is a conservative
    per-token NLL comparable with the AR val NLL of r5h (FW_BASE) and the diffusion bounds of bd.py / mdlm.py.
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


class ResBlockAdaLN(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.ada = nn.Linear(C, 3 * C)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)
        self.fc1 = nn.Linear(C, 2 * C)
        self.fc2 = nn.Linear(2 * C, C)

    def forward(self, x, c):
        sc, sh, g = self.ada(F.silu(c)).chunk(3, dim=-1)
        h = F.rms_norm(x, (x.size(-1),)) * (1 + sc) + sh
        return x + g * self.fc2(F.silu(self.fc1(h)))


class MARLM(nn.Module):
    def __init__(self, c: r5h.Cfg, n_head_blocks=3, param="v"):
        super().__init__()
        self.c, self.param = c, param
        self.backbone = r5h.GPT(c)  # base init first
        C = c.n_embd
        self.t_mlp = nn.Sequential(nn.Linear(64, C), nn.SiLU(), nn.Linear(C, C))
        self.z_proj = nn.Linear(C, C)
        self.x_in = nn.Linear(C, C)
        self.blocks = nn.ModuleList([ResBlockAdaLN(C) for _ in range(n_head_blocks)])
        self.out_ada = nn.Linear(C, 2 * C)
        nn.init.zeros_(self.out_ada.weight)
        nn.init.zeros_(self.out_ada.bias)
        self.out = nn.Linear(C, C)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.log_s = nn.Parameter(torch.tensor(math.log(10.0 / C)))  # exact match -> logit 10; noise -> O(1)

    def target(self, idx):
        return F.rms_norm(self.backbone.wte(idx), (self.c.n_embd,)).detach()

    def head(self, x_tau, tau, z):
        c = self.z_proj(z) + self.t_mlp(r5h.sinusoidal_t(tau.reshape(-1), 64).view(*tau.shape, -1))
        h = self.x_in(x_tau)
        for b in self.blocks:
            h = b(h, c)
        sc, sh = self.out_ada(F.silu(c)).chunk(2, dim=-1)
        pred = self.out(F.rms_norm(h, (h.size(-1),)) * (1 + sc) + sh)
        return pred

    def velocity(self, x_tau, tau, z):
        pred = self.head(x_tau, tau, z)
        if self.param == "v":
            return pred, pred
        v = (x_tau - pred) / tau[..., None].clamp_min(0.05)   # eps-pred -> velocity (tau floor for stability)
        return v, pred

    def logits(self, y_hat):
        return self.log_s.exp() * F.linear(F.rms_norm(y_hat, (y_hat.size(-1),)),
                                           F.rms_norm(self.backbone.wte.weight, (self.c.n_embd,)))

    def forward(self, idx, targets, r=2, bptt=None, diff_mul=4, ce_lam=1.0, g=None, ce_mode="onestep", ode_steps=8):
        _, _, out = self.backbone(idx, None, r=r, bptt=bptt, states_only=True)
        z = out["h_final"]                                     # (B,T,C)
        y = self.target(targets)
        B, T, C = y.shape
        z4 = z.unsqueeze(2).expand(B, T, diff_mul, C)
        y4 = y.unsqueeze(2).expand(B, T, diff_mul, C)
        tau = torch.rand(B, T, diff_mul, generator=g).clamp(1e-3, 1 - 1e-3)
        eps = torch.randn(B, T, diff_mul, C, generator=g)
        x_tau = (1 - tau[..., None]) * eps + tau[..., None] * y4
        v_hat, pred = self.velocity(x_tau, tau, z4)
        tgt = (y4 - eps) if self.param == "v" else eps
        fm = (pred - tgt).pow(2).mean()
        y_hat = x_tau + (1 - tau[..., None]) * v_hat
        if ce_mode == "ode":
            # CE through the actual S-step Euler sampler from pure noise (what eval scores), 1 trajectory
            xs = torch.randn(B, T, C, generator=g)
            for k in range(ode_steps):
                tk = torch.full((B, T), (k + 0.5) / ode_steps if self.param == "eps" else k / ode_steps)
                vk, _ = self.velocity(xs, tk, z)
                xs = xs + vk / ode_steps
            y_hat = xs.unsqueeze(2)
        if ce_lam == 0:
            y_hat = y_hat.detach()  # pure MAR: CE trains only the readout temperature
        lg = self.logits(y_hat[:, :, 0])  # CE on one tau per token (memory: one V-sized row per token, like AR)
        ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), targets.reshape(-1))
        return fm, ce, out

    @torch.no_grad()
    def sample_nll(self, idx, targets, r, steps=8, M=4, g=None):
        _, _, out = self.backbone(idx, None, r=r, states_only=True)
        z = out["h_final"]
        B, T, C = z.shape
        zM = z.unsqueeze(2).expand(B, T, M, C)
        x = torch.randn(B, T, M, C, generator=g)
        for k in range(steps):
            tau = torch.full((B, T, M), (k + 0.5) / steps) if self.param == "eps" else torch.full((B, T, M), k / steps)
            v, _ = self.velocity(x, tau, zM)
            x = x + v / steps
        lpt = torch.stack([F.log_softmax(self.logits(x[:, :, k]), dim=-1).gather(-1, targets[..., None])[..., 0]
                           for k in range(M)], dim=2)          # (B,T,M), one V-sized slab at a time
        return -(torch.logsumexp(lpt, dim=2) - math.log(M))   # (B,T)


@torch.no_grad()
def eval_nll(model, val_batches, r, steps, M, seed=0):
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    tot = [float(model.sample_nll(xb, yb, r, steps, M, g).mean()) for xb, yb in val_batches]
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
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--muon-lr", type=float, default=0.015)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--loop", default="add")
    ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--param", default="v", choices=("v", "eps"))
    ap.add_argument("--head-blocks", type=int, default=3)
    ap.add_argument("--diff-mul", type=int, default=4)
    ap.add_argument("--ce-lam", type=float, default=1.0)
    ap.add_argument("--ode-steps", type=int, default=8)
    ap.add_argument("--ce-mode", default="onestep", choices=("onestep", "ode"),
                    help="onestep: CE on x_tau + (1-tau) v_hat (leaks y at tau->1, miscalibrates s for sampling); "
                         "ode: CE on the S-step sampled endpoint, i.e. train what the metric scores")
    ap.add_argument("--nll-samples", type=int, default=4)
    ap.add_argument("--r-train", default="1,2,3,4")
    ap.add_argument("--r-eval", default="2,4")
    ap.add_argument("--bptt", type=int, default=2)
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

    # ---- self-check: finite loss/grads, causality of the sampled NLL (prefix invariance), param counts
    torch.manual_seed(0)
    m = MARLM(c, a.head_blocks, a.param)
    xb = torch.randint(0, vocab - 1, (2, 33))
    x, y = xb[:, :-1], xb[:, 1:]
    fm, ce, out = m(x, y, r=2, bptt=2, diff_mul=2, ce_lam=a.ce_lam, g=torch.Generator().manual_seed(1),
                    ce_mode=a.ce_mode, ode_steps=a.ode_steps)
    (fm + ce).backward()
    assert torch.isfinite(fm + ce) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    m.eval()
    n1 = m.sample_nll(x, y, 2, 4, 2, torch.Generator().manual_seed(3))
    x2, y2 = x.clone(), y.clone()
    x2[:, 20:] = (x2[:, 20:] + 1) % (vocab - 1)
    y2[:, 20:] = (y2[:, 20:] + 1) % (vocab - 1)
    n2 = m.sample_nll(x2, y2, 2, 4, 2, torch.Generator().manual_seed(3))
    d = (n1[:, :20] - n2[:, :20]).abs().max().item()
    assert d < 1e-4, f"CAUSALITY VIOLATION {d}"
    n_all = sum(p.numel() for p in m.parameters())
    n_bb = sum(p.numel() for p in m.backbone.parameters())
    print(f"SELF-CHECK PASS mar param={a.param} params={n_all:,} (backbone {n_bb:,}, head {n_all - n_bb:,}) "
          f"causal_diff={d:.1e} init_nll={float(n1.mean()):.3f}")
    if a.check:
        return

    torch.manual_seed(a.seed)
    train_rng = np.random.default_rng(a.seed)
    val_rng = np.random.default_rng(a.seed + 99991)
    loop_rng = np.random.default_rng(a.seed + 424242)
    model = MARLM(c, a.head_blocks, a.param)
    torch.manual_seed(a.seed + 7)
    gd = torch.Generator().manual_seed(a.seed + 5)
    val_batches = [r5h.sample_batch(va, a.batch_size, a.block_size, val_rng) for _ in range(a.eval_batches)]
    optims, base_lrs = r5h.build_optimizers(model.backbone, a.lr, a.muon_lr)
    bb_ids = {id(p) for p in model.backbone.parameters()}
    head = [(n, p) for n, p in model.named_parameters() if id(p) not in bb_ids]
    hm = [p for n, p in head if p.dim() >= 2 and "ada" not in n and not n.startswith("out")]
    hm_ids = {id(p) for p in hm}
    optims.append(r5h.Muon([{"params": hm, "fused_splits": 1, "fused_dim": -2}], lr=a.muon_lr, momentum=0.85))
    optims.append(torch.optim.AdamW([p for n, p in head if id(p) not in hm_ids], lr=a.lr, betas=(0.9, 0.95),
                                    weight_decay=0.0))
    base_lrs += [a.muon_lr, a.lr]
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
        x, y = r5h.sample_batch(tr, a.batch_size, a.block_size, train_rng)
        for opt in optims:
            opt.zero_grad(set_to_none=True)
        r_step = int(loop_rng.choice(r_train))
        fm, ce, out = model(x, y, r=r_step, bptt=a.bptt, diff_mul=a.diff_mul, ce_lam=a.ce_lam, g=gd,
                             ce_mode=a.ce_mode, ode_steps=a.ode_steps)
        aux = out["aux"]
        loss = fm + (a.ce_lam if a.ce_lam > 0 else 1.0) * ce \
            + c.aux_coef * torch.stack([s[0] for s in aux]).mean() + c.z_coef * torch.stack([s[1] for s in aux]).mean()
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optims:
            opt.step()
        t_train += time.monotonic() - t0
        last = float(ce.detach())
        if step > a.steps - 50:
            drops.append(float(torch.stack([s[2] for s in aux]).mean()))
        if step % 50 == 0:
            print(json.dumps({"step": step, "fm": round(float(fm), 4), "ce_1step": round(last, 4)}), flush=True)
        if step % a.eval_interval == 0 or step == a.steps:
            ev = {str(rv): round(eval_nll(model, val_batches, rv, a.ode_steps, a.nll_samples), 5) for rv in r_eval}
            ent = {"step": step, "val_nll_by_r": ev, "train_s": round(t_train, 1)}
            curve.append(ent)
            print(json.dumps(ent), flush=True)
    res = {"ok": math.isfinite(last), "args": vars(a), "cfg": asdict(c), "kind": "mar",
           "n_params": sum(p.numel() for p in model.parameters()),
           "final_bound_by_r": curve[-1]["val_nll_by_r"] if curve else None,
           "final_train_ce_1step": round(last, 5), "drop": round(float(np.mean(drops)), 4) if drops else None,
           "train_s": round(t_train, 1), "wall_s": round(time.monotonic() - t_wall, 1), "curve": curve,
           "final": {"val_by_r": curve[-1]["val_nll_by_r"]} if curve else None}
    res["infer_params"] = res["n_params"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print("RESULT", json.dumps({k: res[k] for k in ("ok", "n_params", "final_bound_by_r", "drop")}))


if __name__ == "__main__":
    main()

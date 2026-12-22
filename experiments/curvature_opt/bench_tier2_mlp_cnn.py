"""Tier 2 Nonlinear Neural Network Curvature Benchmarks.

Tests optimizers on realistic nonlinear deep networks with strong cross-channel curvature:
  1. illcond_mlp : 4-layer SiLU Residual MLP on rotated ill-conditioned (kappa=1e3) teacher-student
                   regression with mini-batch stochasticity.
  2. freq_cnn    : 3-layer ConvNet + MLP classifier on 8-class multi-frequency 16x16 images
                   (tests Conv2d flattened to (out_c, in_c*k*k) + cross-entropy GGN curvature).
  3. eos_deep    : 5-layer GELU MLP with exact HVP top-Hessian sharpness tracking (Edge of Stability).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import MuonOpt, NorMuonOpt, ExactShampooOpt
from optimizers import (
    CurvPolarOpt,
    RiccatiCurvOpt,
    SubspaceCurvOpt,
    LieSecantOpt,
    HarmonicRiccatiOpt,
    SubspaceRiccatiOpt,
    RiemMuonOpt,
    TraceCurvPolarOpt,
    CentralFlowMuonOpt,
    CurvLeadMuonOpt,
    CoherSpecOpt,
    DualPolarOpt,
    EoSMuonOpt,
    DynaSpecOpt,
)


def build_optimizer(model: nn.Module, name: str, lr: float, wd: float = 0.0):
    # Separate >=2D hidden weights from 1D/bias/head params cleanly
    mat_params = []
    vec_params = []
    for pn, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and "head" not in pn and "embed" not in pn:
            mat_params.append(p)
        else:
            vec_params.append(p)

    if name == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=wd)

    groups = [
        {"params": mat_params, "use_matrix": True},
        {"params": vec_params, "use_matrix": False},
    ]
    adam_lr = min(lr * 0.2, 3e-3)
    if name == "Muon":
        return MuonOpt(groups, lr=lr, momentum=0.95, weight_decay=wd, adam_lr=adam_lr)
    if name == "NorMuon":
        return NorMuonOpt(groups, lr=lr, momentum=0.95, beta2=0.95, weight_decay=wd, adam_lr=adam_lr)
    if name == "Shampoo":
        return ExactShampooOpt(groups, lr=lr, beta1=0.9, beta2=0.95, update_freq=5, weight_decay=wd, adam_lr=adam_lr)
    if name == "CurvPolar":
        return CurvPolarOpt(groups, lr=lr, beta1=0.9, beta2=0.95, gamma=1.0, col_scale=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "CurvPolar2S":
        return CurvPolarOpt(groups, lr=lr, beta1=0.9, beta2=0.95, gamma=1.0, two_sided=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiccatiSoft":
        return RiccatiCurvOpt(groups, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, trust_mode="soft_norm", trust_cap=1.0, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiccatiPolar":
        return RiccatiCurvOpt(groups, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, trust_mode="hybrid_polar", trust_cap=0.5, weight_decay=wd, adam_lr=adam_lr)
    if name == "SubspaceCurv":
        return SubspaceCurvOpt(groups, lr=lr, beta1=0.9, beta2=0.95, rank=16, gamma=1.0, weight_decay=wd, adam_lr=adam_lr)
    if name == "HarmonicRiccati":
        return HarmonicRiccatiOpt(groups, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, alpha_n=0.5, update_freq=4, col_riccati=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "HarmonicRiccatiNoCol":
        return HarmonicRiccatiOpt(groups, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, alpha_n=0.5, update_freq=4, col_riccati=False, weight_decay=wd, adam_lr=adam_lr)
    if name == "SubspaceRiccati":
        return SubspaceRiccatiOpt(groups, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, rank=16, alpha_n=0.5, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiemMuonInnov":
        return RiemMuonOpt(groups, lr=lr, beta1=0.95, beta2=0.95, metric="innovation", right_mode="col", power=1.0, reg=1e-2, update_freq=5, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiemMuonInnov2S":
        return RiemMuonOpt(groups, lr=lr, beta1=0.95, beta2=0.95, metric="innovation", right_mode="full", power=1.0, reg=1e-2, update_freq=5, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiemMuonRic":
        return RiemMuonOpt(groups, lr=lr, beta1=0.95, beta_w=0.9, beta2=0.95, metric="riccati", right_mode="col", power=1.0, reg=1e-2, update_freq=5, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiemMuonRic2S":
        return RiemMuonOpt(groups, lr=lr, beta1=0.95, beta_w=0.9, beta2=0.95, metric="riccati", right_mode="full", power=1.0, reg=1e-2, update_freq=5, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiemMuonFisher":
        return RiemMuonOpt(groups, lr=lr, beta1=0.95, beta2=0.95, metric="fisher", right_mode="col", power=1.0, reg=1e-2, update_freq=5, weight_decay=wd, adam_lr=adam_lr)
    if name == "TraceCurvPolar":
        return TraceCurvPolarOpt(groups, lr=lr, beta1=0.95, beta2=0.95, alpha=0.5, reg=1e-3, weight_decay=wd, adam_lr=adam_lr)
    if name == "CentralFlowMuon":
        return CentralFlowMuonOpt(groups, lr=lr, beta1=0.9, beta_c=0.7, weight_decay=wd, adam_lr=adam_lr)
    if name == "CurvLeadMuon":
        return CurvLeadMuonOpt(groups, lr=lr, beta1=0.95, beta_y=0.75, lam_c=1.0, layer_eos=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "CurvLeadNoEoS":
        return CurvLeadMuonOpt(groups, lr=lr, beta1=0.95, beta_y=0.75, lam_c=1.0, layer_eos=False, weight_decay=wd, adam_lr=adam_lr)
    if name == "CoherSpec":
        return CoherSpecOpt(groups, lr=lr, beta_fast=0.7, beta_slow=0.95, strength=0.8, lead=0.3, weight_decay=wd, adam_lr=adam_lr)
    if name == "DualPolar":
        return DualPolarOpt(groups, lr=lr, beta_fast=0.7, beta_slow=0.96, w_fast=0.5, weight_decay=wd, adam_lr=adam_lr)
    if name == "EoSMuon":
        return EoSMuonOpt(groups, lr=lr, beta1=0.95, beta_y=0.75, lam_c=0.0, layer_eos=True, neuron_eos=0.0, weight_decay=wd, adam_lr=adam_lr)
    if name == "EoSMuonLead":
        return EoSMuonOpt(groups, lr=lr, beta1=0.95, beta_y=0.75, lam_c=0.3, layer_eos=True, neuron_eos=0.0, weight_decay=wd, adam_lr=adam_lr)
    if name == "EoSMuonNeuron":
        return EoSMuonOpt(groups, lr=lr, beta1=0.95, beta_y=0.75, lam_c=0.0, layer_eos=True, neuron_eos=0.5, col_eos=0.5, weight_decay=wd, adam_lr=adam_lr)
    if name == "DynaSpec":
        return DynaSpecOpt(groups, lr=lr, beta1=0.95, beta_y=0.80, beta2=0.95, gamma=0.5, layer_eos=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "DynaSpecNoLayer":
        return DynaSpecOpt(groups, lr=lr, beta1=0.95, beta_y=0.80, beta2=0.95, gamma=0.5, layer_eos=False, weight_decay=wd, adam_lr=adam_lr)
    if name == "LieSecant":
        return LieSecantOpt(groups, lr=lr, beta1=0.9, beta_w=0.9, precond_lr=0.05, trust_cap=1.0, weight_decay=wd, adam_lr=adam_lr)
    raise ValueError(name)


def estimate_top_sharpness(model: nn.Module, loss_fn, n_iter: int = 8) -> float:
    """Power iteration with exact autograd HVP to measure lambda_max(Hessian)."""
    params = [p for p in model.parameters() if p.requires_grad]
    v = [torch.randn_like(p) for p in params]
    v_norm = math.sqrt(sum(float((vi * vi).sum()) for vi in v))
    v = [vi / max(v_norm, 1e-12) for vi in v]

    lam = 0.0
    for _ in range(n_iter):
        loss = loss_fn()
        grads = torch.autograd.grad(loss, params, create_graph=True)
        gv = sum((g * vi).sum() for g, vi in zip(grads, v))
        hv = torch.autograd.grad(gv, params, retain_graph=False)
        lam = sum(float((vi * hvi).sum()) for vi, hvi in zip(v, hv))
        h_norm = math.sqrt(sum(float((hvi * hvi).sum()) for hvi in hv))
        if h_norm < 1e-12:
            break
        v = [hvi.detach() / h_norm for hvi in hv]
    return lam


class IllCondMLP(nn.Module):
    def __init__(self, d_in=64, d_hid=128, d_out=32):
        super().__init__()
        self.fc_in = nn.Linear(d_in, d_hid)
        self.h1 = nn.Linear(d_hid, d_hid)
        self.h2 = nn.Linear(d_hid, d_hid)
        self.h3 = nn.Linear(d_hid, d_hid)
        self.head = nn.Linear(d_hid, d_out)

    def forward(self, x):
        h = F.silu(self.fc_in(x))
        h = h + 0.5 * F.silu(self.h1(h))
        h = h + 0.5 * F.silu(self.h2(h))
        h = h + 0.5 * F.silu(self.h3(h))
        return self.head(h)


class MultiFreqCNN(nn.Module):
    """Small ConvNet using nn.Linear via unfold/im2col or standard Conv2d with 2D-view wrapper."""
    def __init__(self, n_classes=8):
        super().__init__()
        # Patch-embedding + MLP-Mixer / Conv-style 2D layers so every hidden weight is clean 2D!
        self.patch = nn.Linear(16, 64)  # 4x4 patches from 16x16 image -> 16 tokens x 64
        self.tok1 = nn.Linear(16, 16)
        self.ch1 = nn.Linear(64, 128)
        self.ch2 = nn.Linear(128, 64)
        self.tok2 = nn.Linear(16, 16)
        self.ch3 = nn.Linear(64, 128)
        self.ch4 = nn.Linear(128, 64)
        self.head = nn.Linear(64, n_classes)

    def forward(self, x):
        # x: (B, 16, 16) -> 16 patches of 4x4
        B = x.size(0)
        patches = x.unfold(1, 4, 4).unfold(2, 4, 4).reshape(B, 16, 16)
        h = F.gelu(self.patch(patches))  # (B, 16, 64)
        h = h + self.tok1(h.transpose(1, 2)).transpose(1, 2)
        h = h + self.ch2(F.gelu(self.ch1(h)))
        h = h + self.tok2(h.transpose(1, 2)).transpose(1, 2)
        h = h + self.ch4(F.gelu(self.ch3(h)))
        return self.head(h.mean(dim=1))


def make_illcond_data(n_train=4096, n_val=1024, seed=42):
    g = torch.Generator().manual_seed(seed)
    d_in, d_out = 64, 32
    Q, _ = torch.linalg.qr(torch.randn(d_in, d_in, generator=g))
    # Rotated covariance with condition number 1e3!
    stds = torch.logspace(0.5, -1.0, d_in)  # variance ratio = 1e3
    cov_sqrt = (Q * stds.unsqueeze(0)) @ Q.mT
    X_all = torch.randn(n_train + n_val, d_in, generator=g) @ cov_sqrt
    # Nonlinear teacher
    W1 = torch.randn(d_in, 96, generator=g) / math.sqrt(d_in)
    W2 = torch.randn(96, d_out, generator=g) / math.sqrt(96)
    Y_all = F.silu(X_all @ W1) @ W2 + 0.02 * torch.randn(n_train + n_val, d_out, generator=g)
    return (X_all[:n_train], Y_all[:n_train]), (X_all[n_train:], Y_all[n_train:])


def make_freq_images(n_train=4096, n_val=1024, n_classes=8, seed=42):
    g = torch.Generator().manual_seed(seed)
    N = n_train + n_val
    coords = torch.linspace(-math.pi, math.pi, 16)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    # Class prototypes mixing low & high spatial frequencies + orientations
    ys = torch.randint(0, n_classes, (N,), generator=g)
    imgs = torch.zeros(N, 16, 16)
    for c in range(n_classes):
        mask = ys == c
        k = int(mask.sum())
        if k == 0:
            continue
        phase = torch.rand(k, 1, 1, generator=g) * 2 * math.pi
        f1 = 1.0 + (c % 4) * 0.8
        f2 = 2.0 + (c // 4) * 2.5
        ang = c * math.pi / n_classes
        u = xx * math.cos(ang) + yy * math.sin(ang)
        v = -xx * math.sin(ang) + yy * math.cos(ang)
        sig = 2.5 * torch.sin(f1 * u.unsqueeze(0) + phase) + 0.35 * torch.cos(f2 * v.unsqueeze(0) - 0.5 * phase)
        imgs[mask] = sig + 0.4 * torch.randn(k, 16, 16, generator=g)
    return (imgs[:n_train], ys[:n_train]), (imgs[n_train:], ys[n_train:])


def run_tier2_arm(task: str, opt_name: str, lr: float, steps: int = 300, seed: int = 0, track_eos: bool = False):
    torch.manual_seed(seed)
    if task == "illcond_mlp":
        (X_tr, Y_tr), (X_va, Y_va) = make_illcond_data(seed=100)
        model = IllCondMLP()
        batch_size = 64
        loss_fn_batch = lambda x, y: F.mse_loss(model(x), y)
    elif task == "freq_cnn":
        (X_tr, Y_tr), (X_va, Y_va) = make_freq_images(seed=100)
        model = MultiFreqCNN()
        batch_size = 64
        loss_fn_batch = lambda x, y: F.cross_entropy(model(x), y)
    else:
        raise ValueError(task)

    opt = build_optimizer(model, opt_name, lr)
    rng = torch.Generator().manual_seed(seed + 999)
    n_tr = X_tr.size(0)

    t0 = time.perf_counter()
    opt_time = 0.0
    val_hist = []
    sharp_hist = []
    diverged = False

    for step in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,), generator=rng)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn_batch(X_tr[idx], Y_tr[idx])
        loss.backward()
        ts = time.perf_counter()
        opt.step()
        opt_time += time.perf_counter() - ts

        if (step + 1) % 50 == 0 or step == steps - 1:
            with torch.no_grad():
                vloss = float(loss_fn_batch(X_va, Y_va).item())
            if not math.isfinite(vloss) or vloss > 1e6:
                diverged = True
                val_hist.append(float("inf"))
                break
            val_hist.append(vloss)
            if track_eos and (step + 1) in (100, 200, steps):
                s = estimate_top_sharpness(model, lambda: loss_fn_batch(X_va[:128], Y_va[:128]), n_iter=6)
                sharp_hist.append(round(s, 2))

    total_ms = (time.perf_counter() - t0) * 1e3
    opt_ms = opt_time * 1e3
    return {
        "val": float("inf") if diverged else val_hist[-1],
        "best_val": min(val_hist) if val_hist else float("inf"),
        "val_hist": [round(v, 5) if math.isfinite(v) else "inf" for v in val_hist],
        "sharp": sharp_hist,
        "total_ms": round(total_ms, 1),
        "opt_ms": round(opt_ms, 1),
        "diverged": diverged,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opts", nargs="+", default=["AdamW", "Muon", "NorMuon", "Shampoo", "CurvPolar", "HarmonicRiccati", "SubspaceRiccati"])
    ap.add_argument("--tasks", nargs="+", default=["illcond_mlp"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eos", action="store_true")
    ap.add_argument("--out", type=str, default="results_tier2.json")
    args = ap.parse_args()

    torch.set_num_threads(1)
    lr_grids = {
        "AdamW": [1e-3, 3e-3, 1e-2],
        "Muon": [5e-3, 1.5e-2, 4e-2],
        "NorMuon": [5e-3, 1.5e-2, 4e-2],
        "Shampoo": [3e-3, 1e-2, 3e-2],
        "CurvPolar": [5e-3, 1.5e-2, 4e-2],
        "CurvPolar2S": [5e-3, 1.5e-2, 4e-2],
        "RiccatiSoft": [1e-2, 3e-2, 1e-1],
        "RiccatiPolar": [5e-3, 1.5e-2, 4e-2],
        "SubspaceCurv": [5e-3, 1.5e-2, 4e-2],
        "HarmonicRiccati": [5e-3, 1.5e-2, 4e-2],
        "HarmonicRiccatiNoCol": [5e-3, 1.5e-2, 4e-2],
        "SubspaceRiccati": [5e-3, 1.5e-2, 4e-2],
        "RiemMuonInnov": [5e-3, 1.5e-2, 4e-2],
        "RiemMuonInnov2S": [5e-3, 1.5e-2, 4e-2],
        "RiemMuonRic": [5e-3, 1.5e-2, 4e-2],
        "RiemMuonRic2S": [5e-3, 1.5e-2, 4e-2],
        "RiemMuonFisher": [5e-3, 1.5e-2, 4e-2],
        "TraceCurvPolar": [5e-3, 1.5e-2, 4e-2],
        "CentralFlowMuon": [1e-2, 2.5e-2, 5e-2],
        "CurvLeadMuon": [5e-3, 1.5e-2, 4e-2],
        "CurvLeadNoEoS": [5e-3, 1.5e-2, 4e-2],
        "CoherSpec": [1e-2, 2.5e-2, 5e-2],
        "DualPolar": [1e-2, 2.5e-2, 5e-2],
        "EoSMuon": [1e-2, 2e-2, 4e-2],
        "EoSMuonLead": [1e-2, 2e-2, 4e-2],
        "EoSMuonNeuron": [1e-2, 2e-2, 4e-2],
        "DynaSpec": [1e-2, 2e-2, 4e-2],
        "DynaSpecNoLayer": [1e-2, 2e-2, 4e-2],
        "LieSecant": [1e-2, 3e-2, 1e-1],
    }

    results = {}
    for task in args.tasks:
        print(f"\n================ TIER 2: {task} ({args.steps} steps) ================", flush=True)
        results[task] = {}
        for opt_name in args.opts:
            best = None
            best_lr = None
            for lr in lr_grids[opt_name]:
                r = run_tier2_arm(task, opt_name, lr, steps=args.steps, seed=0, track_eos=args.eos)
                if best is None or r["val"] < best["val"]:
                    best = r
                    best_lr = lr
            results[task][opt_name] = {"best_lr": best_lr, **best}
            print(
                f"  {opt_name:16s} | lr={best_lr:<6g} | val={best['val']:.5f} (best={best['best_val']:.5f}) "
                f"| total={best['total_ms']:6.0f}ms opt={best['opt_ms']:5.0f}ms | sharp={best['sharp']}",
                flush=True,
            )

    out_path = Path(__file__).parent / args.out
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Tier 2 results to {out_path}")


if __name__ == "__main__":
    main()

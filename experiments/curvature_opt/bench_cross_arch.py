"""Cross-Architecture & LR-Robustness Validation Suite.

Tests our top curvature-dynamics optimizers (SpikedGGN_r16, GGNMuon_Scal, CurvionFast) vs
strong tuned baselines (AdamW, Muon_b0.85, NorMuon_b0.85) on TWO brand-new, unseen neural architectures:
  1. Deep Bottleneck ResNet-Classifier (16-class noisy multi-scale correlated spectral patterns,
     Cross-Entropy loss, 6 Pre-Norm SwiGLU residual layers with 2x width bottlenecks) — 3 seeds!
  2. Wide LR-Sensitivity Sweep on illcond_mlp across 6 learning rates [0.003, 0.007, 0.015, 0.03, 0.06, 0.12]
     to test stability & hyper-parameter robustness!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import MuonOpt, NorMuonOpt
from optimizers import SpikedGGNPolarOpt, ScalablePolarGGNOpt, CurvionOpt
from bench_tier2_mlp_cnn import IllCondMLP, make_illcond_data


class RMSNorm1D(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class DeepBottleneckResNet(nn.Module):
    """6-block Pre-Norm SwiGLU ResNet with 2x bottleneck projections (unseen architecture!)."""
    def __init__(self, d_in=64, d_hid=96, n_classes=16, n_blocks=6):
        super().__init__()
        self.inp = nn.Linear(d_in, d_hid, bias=False)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln": RMSNorm1D(d_hid),
                "w_gate": nn.Linear(d_hid, 2 * d_hid, bias=False),
                "w_up": nn.Linear(d_hid, 2 * d_hid, bias=False),
                "w_down": nn.Linear(2 * d_hid, d_hid, bias=False),
            })
            for _ in range(n_blocks)
        ])
        self.ln_f = RMSNorm1D(d_hid)
        self.head = nn.Linear(d_hid, n_classes)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            u = b["ln"](h)
            h = h + 0.5 * b["w_down"](F.silu(b["w_gate"](u)) * b["w_up"](u))
        return self.head(self.ln_f(h))


def make_hard_cls_data(n_train=4096, n_val=1024, d_in=64, n_classes=16, seed=777):
    """Hard 16-class non-linear classification with rotated ill-conditioned features (kappa=1e3)
    where class boundaries depend on BOTH large-variance and small-variance feature interactions!"""
    g = torch.Generator().manual_seed(seed)
    N = n_train + n_val
    Q, _ = torch.linalg.qr(torch.randn(d_in, d_in, generator=g))
    stds = torch.logspace(0.75, -0.75, d_in)  # variance kappa = 1e3
    cov_sqrt = (Q * stds.unsqueeze(0)) @ Q.mT
    Z = torch.randn(N, d_in, generator=g)  # isotropic latent coordinates
    X = Z @ cov_sqrt  # rotated ill-conditioned observed features!
    # Nonlinear teacher in LATENT Z space (so small-variance features in X matter equally to large ones!)
    W1 = torch.randn(d_in, 128, generator=g) / math.sqrt(d_in)
    W2 = torch.randn(128, n_classes, generator=g) / math.sqrt(128)
    logits = (F.gelu(Z @ W1) @ W2) * 3.0 + 0.35 * torch.randn(N, n_classes, generator=g)
    Y = logits.argmax(dim=-1)
    return (X[:n_train], Y[:n_train]), (X[n_train:], Y[n_train:])


def build_opt(model: nn.Module, name: str, lr: float):
    mat_params = [p for pn, p in model.named_parameters() if p.requires_grad and p.ndim == 2 and "head" not in pn]
    vec_params = [p for pn, p in model.named_parameters() if p.requires_grad and not (p.ndim == 2 and "head" not in pn)]
    if name == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    groups = [{"params": mat_params, "use_matrix": True}, {"params": vec_params, "use_matrix": False}]
    adam_lr = min(lr * 0.2, 3e-3)
    if name == "Muon_b0.85":
        return MuonOpt(groups, lr=lr, momentum=0.85, weight_decay=0.01, adam_lr=adam_lr)
    if name == "NorMuon_b0.85":
        return NorMuonOpt(groups, lr=lr, momentum=0.85, beta2=0.95, weight_decay=0.01, adam_lr=adam_lr)
    if name == "CurvionFast":
        return CurvionOpt(groups, lr=lr, beta1=0.85, pre_power=0.5, use_coherence=False, layer_eos=True, row_norm=True, weight_decay=0.01, adam_lr=adam_lr)
    if name == "GGNMuon_Scal":
        return ScalablePolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.25, reg=1e-2, update_freq=10, scalable=True, layer_eos=True, row_norm=True, weight_decay=0.01, adam_lr=adam_lr)
    if name == "SpikedGGN_r16":
        return SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=16, power=0.35, update_freq=2, layer_eos=True, row_norm=True, weight_decay=0.01, adam_lr=adam_lr)
    if name == "SpikedGGN_Pure":
        return SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=16, power=0.35, update_freq=2, layer_eos=False, row_norm=False, weight_decay=0.01, adam_lr=adam_lr)
    raise ValueError(name)


def run_cross_arch():
    (X_tr, Y_tr), (X_va, Y_va) = make_hard_cls_data()
    opts = {
        "AdamW": [1e-3, 3e-3, 1e-2],
        "Muon_b0.85": [1e-2, 2e-2, 4e-2],
        "NorMuon_b0.85": [1e-2, 2e-2, 4e-2],
        "CurvionFast": [1e-2, 2e-2, 4e-2],
        "GGNMuon_Scal": [1e-2, 2e-2, 4e-2],
        "SpikedGGN_r16": [1e-2, 2e-2, 4e-2],
        "SpikedGGN_Pure": [1e-2, 2e-2, 4e-2],
    }
    print("=== CROSS-ARCHITECTURE: 6-Block Pre-Norm SwiGLU ResNet (16-class hard CE, 3 seeds, 300 steps) ===", flush=True)
    res = {}
    for name, lrs in opts.items():
        best = None
        for lr in lrs:
            vlosses, vaccs = [], []
            t_opt = 0.0
            for s in (0, 1, 2):
                torch.manual_seed(s)
                model = DeepBottleneckResNet()
                opt = build_opt(model, name, lr)
                rng = torch.Generator().manual_seed(s + 500)
                for _ in range(300):
                    idx = torch.randint(0, X_tr.size(0), (64,), generator=rng)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(X_tr[idx]), Y_tr[idx])
                    loss.backward()
                    ts = time.perf_counter()
                    opt.step()
                    t_opt += time.perf_counter() - ts
                model.eval()
                with torch.no_grad():
                    logits = model(X_va)
                    vlosses.append(float(F.cross_entropy(logits, Y_va).item()))
                    vaccs.append(float((logits.argmax(-1) == Y_va).float().mean().item()))
                if hasattr(opt, "remove_hooks"):
                    opt.remove_hooks()
            m_l = sum(vlosses) / len(vlosses)
            sd_l = math.sqrt(sum((v - m_l) ** 2 for v in vlosses) / len(vlosses))
            m_a = sum(vaccs) / len(vaccs)
            if best is None or m_l < best["val_loss"]:
                best = {"lr": lr, "val_loss": round(m_l, 4), "std": round(sd_l, 4), "val_acc": round(m_a * 100, 2), "opt_ms": round(t_opt / 3 * 1e3, 1)}
        res[name] = best
        print(
            f"  {name:16s} | lr={best['lr']:<6g} | val_ce={best['val_loss']:.4f} +/- {best['std']:.4f} "
            f"| acc={best['val_acc']:5.2f}% | opt={best['opt_ms']:6.0f}ms",
            flush=True,
        )
    return res


def run_lr_robustness():
    (X_tr, Y_tr), (X_va, Y_va) = make_illcond_data(seed=100)
    lrs = [0.005, 0.01, 0.02, 0.04, 0.08, 0.16]
    opts = ["Muon_b0.85", "NorMuon_b0.85", "CurvionFast", "SpikedGGN_r16"]
    print("\n=== LR ROBUSTNESS SWEEP (illcond_mlp, 300 steps, 6 LRs: 0.005..0.16) ===", flush=True)
    res = {}
    for name in opts:
        row = {}
        line = []
        for lr in lrs:
            torch.manual_seed(0)
            model = IllCondMLP()
            opt = build_opt(model, name, lr)
            rng = torch.Generator().manual_seed(999)
            diverged = False
            for _ in range(300):
                idx = torch.randint(0, X_tr.size(0), (64,), generator=rng)
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(X_tr[idx]), Y_tr[idx])
                if not math.isfinite(float(loss.item())) or float(loss.item()) > 1e4:
                    diverged = True
                    break
                loss.backward()
                opt.step()
            with torch.no_grad():
                vl = float("inf") if diverged else float(F.mse_loss(model(X_va), Y_va).item())
            if hasattr(opt, "remove_hooks"):
                opt.remove_hooks()
            row[str(lr)] = "DIV" if not math.isfinite(vl) else round(vl, 5)
            line.append(f"{lr}:{row[str(lr)]}")
        res[name] = row
        print(f"  {name:15s} | " + "  ".join(line), flush=True)
    return res


def main():
    torch.set_num_threads(1)
    r_cls = run_cross_arch()
    r_lr = run_lr_robustness()
    out = Path(__file__).parent / "results_cross_arch_and_lr.json"
    out.write_text(json.dumps({"resnet_cls": r_cls, "lr_robustness": r_lr}, indent=2))
    print(f"\nSaved to {out}", flush=True)


if __name__ == "__main__":
    main()

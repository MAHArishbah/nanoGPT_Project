"""Surgical ablation of EoSMuonLead & WienerEoS vs tuned-momentum Muon on illcond_mlp (multi-seed!)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from baselines import MuonOpt, NorMuonOpt
from optimizers import WienerEoSOpt
from bench_tier2_mlp_cnn import IllCondMLP, make_illcond_data


def build_opt(model, name: str, lr: float):
    mat_params = [p for pn, p in model.named_parameters() if p.requires_grad and p.ndim == 2 and "head" not in pn]
    vec_params = [p for pn, p in model.named_parameters() if p.requires_grad and not (p.ndim == 2 and "head" not in pn)]
    groups = [{"params": mat_params, "use_matrix": True}, {"params": vec_params, "use_matrix": False}]
    adam_lr = min(lr * 0.2, 3e-3)

    if name.startswith("Muon_b"):
        beta = float(name.split("_b")[1])
        return MuonOpt(groups, lr=lr, momentum=beta, weight_decay=0.0, adam_lr=adam_lr)
    if name == "NorMuon_b0.95":
        return NorMuonOpt(groups, lr=lr, momentum=0.95, beta2=0.95, weight_decay=0.0, adam_lr=adam_lr)
    if name == "LeadOnly_0.3":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=0.3, layer_eos=False, adam_lr=adam_lr)
    if name == "EoSOnly":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=0.0, layer_eos=True, adam_lr=adam_lr)
    if name == "EoSLead_0.3":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=0.3, layer_eos=True, adam_lr=adam_lr)
    if name == "EoSLead_0.5":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=0.5, layer_eos=True, adam_lr=adam_lr)
    if name == "WienerEoS":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=None, lam_max=0.6, layer_eos=True, adam_lr=adam_lr)
    if name == "WienerEoS_JL16":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=None, lam_max=0.6, layer_eos=True, jl_rank=16, adam_lr=adam_lr)
    if name == "WienerEoS_Nor":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=None, lam_max=0.6, layer_eos=True, row_norm=True, adam_lr=adam_lr)
    raise ValueError(name)


def eval_arm(name: str, lr: float, seeds=(0, 1, 2), steps: int = 300):
    (X_tr, Y_tr), (X_va, Y_va) = make_illcond_data(seed=100)
    vals = []
    t_opt = 0.0
    for s in seeds:
        torch.manual_seed(s)
        model = IllCondMLP()
        opt = build_opt(model, name, lr)
        rng = torch.Generator().manual_seed(s + 999)
        for _ in range(steps):
            idx = torch.randint(0, X_tr.size(0), (64,), generator=rng)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(X_tr[idx]), Y_tr[idx])
            loss.backward()
            ts = time.perf_counter()
            opt.step()
            t_opt += time.perf_counter() - ts
        with torch.no_grad():
            vals.append(float(F.mse_loss(model(X_va), Y_va).item()))
    mean_v = sum(vals) / len(vals)
    std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / len(vals))
    return mean_v, std_v, vals, (t_opt / len(seeds)) * 1e3


def main():
    torch.set_num_threads(1)
    arms = [
        ("Muon_b0.95", [1e-2, 1.5e-2, 2e-2, 3e-2]),
        ("Muon_b0.90", [1e-2, 1.5e-2, 2e-2, 3e-2]),
        ("Muon_b0.85", [1e-2, 1.5e-2, 2e-2, 3e-2]),
        ("Muon_b0.80", [1e-2, 1.5e-2, 2e-2, 3e-2]),
        ("NorMuon_b0.95", [1e-2, 1.5e-2, 2e-2, 3e-2]),
        ("LeadOnly_0.3", [1e-2, 1.5e-2, 2e-2, 3e-2]),
        ("EoSOnly", [1e-2, 1.5e-2, 2e-2, 3e-2]),
        ("EoSLead_0.3", [1e-2, 1.5e-2, 2e-2, 3e-2]),
        ("EoSLead_0.5", [1e-2, 1.5e-2, 2e-2, 3e-2]),
        ("WienerEoS", [1e-2, 1.5e-2, 2e-2, 3e-2]),
        ("WienerEoS_JL16", [1e-2, 1.5e-2, 2e-2, 3e-2]),
        ("WienerEoS_Nor", [1e-2, 1.5e-2, 2e-2, 3e-2]),
    ]
    print("=== SURGICAL ABLATION (3 seeds, 300 steps, illcond_mlp) ===", flush=True)
    res = {}
    for name, lrs in arms:
        best = None
        for lr in lrs:
            m, sd, vs, ms = eval_arm(name, lr, seeds=(0, 1, 2), steps=300)
            if best is None or m < best["mean"]:
                best = {"lr": lr, "mean": m, "std": sd, "vals": vs, "opt_ms": round(ms, 1)}
        res[name] = best
        print(
            f"  {name:16s} | best_lr={best['lr']:<6g} | val={best['mean']:.5f} +/- {best['std']:.5f} "
            f"| opt={best['opt_ms']:5.0f}ms",
            flush=True,
        )
    out = Path(__file__).parent / "results_ablation_wienereos.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"Saved to {out}", flush=True)


if __name__ == "__main__":
    main()

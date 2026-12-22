"""Iteration 9 3-seed benchmark on illcond_mlp: ScalablePolarGGN (GGN-Muon) + Curvion ablation!"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from optimizers import ScalablePolarGGNOpt, CurvionOpt
from bench_tier2_mlp_cnn import IllCondMLP, make_illcond_data, estimate_top_sharpness


def build_opt(model, name: str, lr: float):
    mat_params = [p for pn, p in model.named_parameters() if p.requires_grad and p.ndim == 2 and "head" not in pn]
    vec_params = [p for pn, p in model.named_parameters() if p.requires_grad and not (p.ndim == 2 and "head" not in pn)]
    groups = [{"params": mat_params, "use_matrix": True}, {"params": vec_params, "use_matrix": False}]
    adam_lr = min(lr * 0.2, 3e-3)

    if name == "GGNMuon_p25_Full":
        return ScalablePolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.25, reg=1e-2, update_freq=10, scalable=False, layer_eos=True, row_norm=True, adam_lr=adam_lr)
    if name == "GGNMuon_p25_Scal":
        return ScalablePolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.25, reg=1e-2, update_freq=10, scalable=True, layer_eos=True, row_norm=True, adam_lr=adam_lr)
    if name == "GGNMuon_p25_NoEoS":
        return ScalablePolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.25, reg=1e-2, update_freq=10, scalable=True, layer_eos=False, row_norm=True, adam_lr=adam_lr)
    if name == "GGNMuon_InOnly25":
        return ScalablePolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.25, reg=1e-2, update_freq=10, scalable=True, ggn_side="input", layer_eos=True, row_norm=True, adam_lr=adam_lr)
    if name == "GGNMuon_GradOnly25":
        return ScalablePolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.25, reg=1e-2, update_freq=10, scalable=True, ggn_side="grad", layer_eos=True, row_norm=True, adam_lr=adam_lr)
    if name == "GGNMuon_p15_Scal":
        # Even gentler root? No, p=0.25 uses inv_fourth; test reg=1e-3 (stronger GGN conditioning!)
        return ScalablePolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.25, reg=1e-3, update_freq=10, scalable=True, layer_eos=True, row_norm=True, adam_lr=adam_lr)
    if name == "CurvionFast":
        return CurvionOpt(groups, lr=lr, beta1=0.85, pre_power=0.5, pre_mode="ada", use_coherence=False, layer_eos=True, row_norm=True, adam_lr=adam_lr)
    if name == "CurvionMatrix":
        return CurvionOpt(groups, lr=lr, beta1=0.85, pre_power=0.5, pre_mode="ada", use_coherence=True, coher_strength=0.4, layer_eos=True, row_norm=True, adam_lr=adam_lr)
    raise ValueError(name)


def eval_arm(name: str, lr: float, seeds=(0, 1, 2), steps: int = 300):
    (X_tr, Y_tr), (X_va, Y_va) = make_illcond_data(seed=100)
    vals = []
    sharps = []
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
        if s == 0:
            if hasattr(opt, "remove_hooks"):
                opt.remove_hooks()
            sharps.append(round(estimate_top_sharpness(model, lambda: F.mse_loss(model(X_va[:128]), Y_va[:128]), n_iter=6), 2))
        elif hasattr(opt, "remove_hooks"):
            opt.remove_hooks()
    mean_v = sum(vals) / len(vals)
    std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / len(vals))
    return mean_v, std_v, vals, (t_opt / len(seeds)) * 1e3, sharps[0]


def main():
    torch.set_num_threads(1)
    arms = [
        "GGNMuon_p25_Full",
        "GGNMuon_p25_Scal",
        "GGNMuon_p25_NoEoS",
        "GGNMuon_p15_Scal",
        "GGNMuon_InOnly25",
        "GGNMuon_GradOnly25",
        "CurvionFast",
        "CurvionMatrix",
    ]
    lrs = [1.5e-2, 2e-2, 3e-2]
    print("=== ITERATION 9 (3 seeds, 300 steps, illcond_mlp, GGN-Muon & Curvion) ===", flush=True)
    res = {}
    for name in arms:
        best = None
        for lr in lrs:
            m, sd, vs, ms, sh = eval_arm(name, lr, seeds=(0, 1, 2), steps=300)
            if best is None or m < best["mean"]:
                best = {"lr": lr, "mean": m, "std": sd, "vals": vs, "opt_ms": round(ms, 1), "sharp": sh}
        res[name] = best
        print(
            f"  {name:18s} | lr={best['lr']:<6g} | val={best['mean']:.5f} +/- {best['std']:.5f} "
            f"| sharp={best['sharp']:5.2f} | opt={best['opt_ms']:5.0f}ms",
            flush=True,
        )
    out = Path(__file__).parent / "results_iter9_mlp.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"Saved to {out}", flush=True)


if __name__ == "__main__":
    main()

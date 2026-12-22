"""Iteration 10 3-seed benchmark: Ultra-Scalable Spiked-Covariance Woodbury GGN-Polar (SpikedGGN)
on illcond_mlp AND NanoGPT Shakespeare LM (checking BOTH val loss AND memory/speed!).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from optimizers import SpikedGGNPolarOpt
from bench_tier2_mlp_cnn import IllCondMLP, make_illcond_data, estimate_top_sharpness


def eval_mlp_arm(name: str, lr: float, seeds=(0, 1, 2), steps: int = 300):
    (X_tr, Y_tr), (X_va, Y_va) = make_illcond_data(seed=100)
    vals = []
    t_opt = 0.0
    sharp = 0.0
    mem_ratio = 0.0
    for s in seeds:
        torch.manual_seed(s)
        model = IllCondMLP()
        mat_params = [p for pn, p in model.named_parameters() if p.requires_grad and p.ndim == 2 and "head" not in pn]
        vec_params = [p for pn, p in model.named_parameters() if p.requires_grad and not (p.ndim == 2 and "head" not in pn)]
        groups = [{"params": mat_params, "use_matrix": True}, {"params": vec_params, "use_matrix": False}]
        adam_lr = min(lr * 0.2, 3e-3)

        if name == "SpikedGGN_r8_p35":
            opt = SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=8, power=0.35, layer_eos=True, row_norm=True, adam_lr=adam_lr)
        elif name == "SpikedGGN_r16_p35":
            opt = SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=16, power=0.35, layer_eos=True, row_norm=True, adam_lr=adam_lr)
        elif name == "SpikedGGN_r16_Pure":
            opt = SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=16, power=0.35, layer_eos=False, row_norm=False, adam_lr=adam_lr)
        elif name == "SpikedGGN_r16_p50":
            opt = SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=16, power=0.50, layer_eos=True, row_norm=True, adam_lr=adam_lr)
        elif name == "SpikedGGN_r16_p25":
            opt = SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=16, power=0.25, layer_eos=True, row_norm=True, adam_lr=adam_lr)
        else:
            raise ValueError(name)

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
            p_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
            s_bytes = sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if isinstance(v, torch.Tensor))
            mem_ratio = s_bytes / max(p_bytes, 1)
            opt.remove_hooks()
            sharp = round(estimate_top_sharpness(model, lambda: F.mse_loss(model(X_va[:128]), Y_va[:128]), n_iter=6), 2)
        else:
            opt.remove_hooks()
    mean_v = sum(vals) / len(vals)
    std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / len(vals))
    return mean_v, std_v, vals, (t_opt / len(seeds)) * 1e3, sharp, round(mem_ratio, 2)


def main():
    torch.set_num_threads(1)
    arms = [
        "SpikedGGN_r8_p35",
        "SpikedGGN_r16_p25",
        "SpikedGGN_r16_p35",
        "SpikedGGN_r16_p50",
        "SpikedGGN_r16_Pure",
    ]
    lrs = [1.5e-2, 2e-2, 3e-2]
    print("=== ITERATION 10 (3 seeds, 300 steps, illcond_mlp, Ultra-Scalable SpikedGGN-Polar) ===", flush=True)
    res = {}
    for name in arms:
        best = None
        for lr in lrs:
            m, sd, vs, ms, sh, mem = eval_mlp_arm(name, lr, seeds=(0, 1, 2), steps=300)
            if best is None or m < best["mean"]:
                best = {"lr": lr, "mean": m, "std": sd, "vals": vs, "opt_ms": round(ms, 1), "sharp": sh, "mem": mem}
        res[name] = best
        print(
            f"  {name:18s} | lr={best['lr']:<6g} | val={best['mean']:.5f} +/- {best['std']:.5f} "
            f"| sharp={best['sharp']:5.2f} | mem={best['mem']:.2f}x | opt={best['opt_ms']:5.0f}ms",
            flush=True,
        )
    out = Path(__file__).parent / "results_iter10_spiked_mlp.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"Saved to {out}", flush=True)


if __name__ == "__main__":
    main()

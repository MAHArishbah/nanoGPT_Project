"""Quick Tier 1 verification of Iteration 2 optimizers: fixed CurvPolar, HarmonicRiccati, SubspaceRiccati."""

import json
from pathlib import Path
import torch

from bench_tier1_synthetic import run_task
import bench_tier1_synthetic as bt1
from optimizers import CurvPolarOpt, HarmonicRiccatiOpt, SubspaceRiccatiOpt


orig_make = bt1.make_optimizers


def make_v2(params, name: str, lr: float):
    if name == "CurvPolarFix":
        return CurvPolarOpt(params, lr=lr, beta1=0.9, beta2=0.95, gamma=1.0, col_scale=True)
    if name == "CurvPolarNoCol":
        return CurvPolarOpt(params, lr=lr, beta1=0.9, beta2=0.95, gamma=1.0, col_scale=False)
    if name == "HarmonicRiccati":
        return HarmonicRiccatiOpt(params, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, alpha_n=0.5, update_freq=4, col_riccati=True)
    if name == "HarmonicRiccatiNoCol":
        return HarmonicRiccatiOpt(params, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, alpha_n=0.5, update_freq=4, col_riccati=False)
    if name == "SubspaceRiccati":
        return SubspaceRiccatiOpt(params, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, rank=16, alpha_n=0.5)
    return orig_make(params, name, lr)


bt1.make_optimizers = make_v2


def main():
    torch.set_num_threads(1)
    opts = ["CurvPolarFix", "CurvPolarNoCol", "HarmonicRiccati", "HarmonicRiccatiNoCol", "SubspaceRiccati"]
    lrs = [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    out = {}
    for task in ["quad_clean", "quad_noisy", "deep_linear", "matrix_rosenbrock"]:
        print(f"\n=== V2 TIER 1: {task} ===", flush=True)
        out[task] = {}
        for opt in opts:
            best = None
            best_lr = None
            for lr in lrs:
                r = run_task(task, opt, lr, steps=400, seed=0)
                if best is None or r["final"] < best["final"]:
                    best = r
                    best_lr = lr
            out[task][opt] = {"best_lr": best_lr, **best}
            ratio = best["final"] / max(best["init"], 1e-12)
            print(
                f"  {opt:20s} | lr={best_lr:<6g} | final={best['final']:10.3e} "
                f"| best={best['best']:10.3e} | ratio={ratio:9.2e} | {best['ms']:6.0f}ms",
                flush=True,
            )
    (Path(__file__).parent / "results_tier1_v2.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

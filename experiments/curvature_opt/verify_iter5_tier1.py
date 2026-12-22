"""Tier 1 verification of Iteration 4 & 5 optimizers: EoSMuon, DynaSpec, CoherSpec."""

import json
from pathlib import Path
import torch

import bench_tier1_synthetic as bt1
from bench_tier1_synthetic import run_task
from optimizers import EoSMuonOpt, DynaSpecOpt, CoherSpecOpt

orig_make = bt1.make_optimizers


def make_iter5(params, name: str, lr: float):
    if name == "EoSMuon":
        return EoSMuonOpt(params, lr=lr, beta1=0.9, beta_y=0.75, lam_c=0.0, layer_eos=True)
    if name == "EoSMuonNeuron":
        return EoSMuonOpt(params, lr=lr, beta1=0.9, beta_y=0.75, lam_c=0.0, layer_eos=True, neuron_eos=0.5, col_eos=0.5)
    if name == "DynaSpec":
        return DynaSpecOpt(params, lr=lr, beta1=0.9, beta_y=0.75, beta2=0.95, gamma=0.5, layer_eos=True)
    if name == "CoherSpec":
        return CoherSpecOpt(params, lr=lr, beta_fast=0.7, beta_slow=0.95, strength=0.8, lead=0.0)
    return orig_make(params, name, lr)


bt1.make_optimizers = make_iter5


def main():
    torch.set_num_threads(1)
    opts = ["EoSMuon", "EoSMuonNeuron", "DynaSpec", "CoherSpec"]
    lrs = [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    out = {}
    for task in ["quad_clean", "quad_noisy", "deep_linear", "matrix_rosenbrock"]:
        print(f"\n=== ITER 5 TIER 1: {task} ===", flush=True)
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
                f"  {opt:16s} | lr={best_lr:<6g} | final={best['final']:10.3e} "
                f"| best={best['best']:10.3e} | ratio={ratio:9.2e} | {best['ms']:6.0f}ms",
                flush=True,
            )
    (Path(__file__).parent / "results_tier1_iter5.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

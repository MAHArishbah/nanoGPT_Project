"""Tier 1 Controlled Curvature Benchmarks.

Four diagnostic non-trivial curvature landscapes to expose exact geometric strengths & failure modes:
  1. Rotated Ill-Conditioned Matrix Quadratic (kappa = 1e4, noiseless) -> tests true inverse curvature!
  2. Rotated Ill-Conditioned Matrix Quadratic (kappa = 1e4, stochastic mini-batch noise) -> tests SNR + curvature!
  3. Deep Linear Network / 4-Layer Matrix Factorization (W4 W3 W2 W1 = A) -> non-convex, saddles, evolving curvature!
  4. Coupled Matrix River-Valley (Rosenbrock + ill-conditioned canyon) -> exposes Muon late-stage overshooting!

Every optimizer gets a fair small LR grid sweep on each task and reports best final loss,
convergence curve, and wall-clock time.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import torch

from baselines import MuonOpt, NorMuonOpt, ExactShampooOpt
from optimizers import CurvPolarOpt, RiccatiCurvOpt, SubspaceCurvOpt, LieSecantOpt


def make_optimizers(params, name: str, lr: float):
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    if name == "Muon":
        return MuonOpt(params, lr=lr, momentum=0.9, weight_decay=0.0)
    if name == "NorMuon":
        return NorMuonOpt(params, lr=lr, momentum=0.9, beta2=0.95, weight_decay=0.0)
    if name == "Shampoo":
        return ExactShampooOpt(params, lr=lr, beta1=0.9, beta2=0.95, update_freq=5, graft_rms=True)
    if name == "CurvPolar":
        return CurvPolarOpt(params, lr=lr, beta1=0.9, beta2=0.95, gamma=1.0, col_scale=True)
    if name == "CurvPolar2S":
        return CurvPolarOpt(params, lr=lr, beta1=0.9, beta2=0.95, gamma=1.0, two_sided=True)
    if name == "RiccatiRaw":
        return RiccatiCurvOpt(params, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, trust_mode="raw")
    if name == "RiccatiSoft":
        return RiccatiCurvOpt(params, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, trust_mode="soft_norm", trust_cap=1.0)
    if name == "RiccatiPolar":
        return RiccatiCurvOpt(params, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, trust_mode="hybrid_polar", trust_cap=0.5)
    if name == "SubspaceCurv":
        return SubspaceCurvOpt(params, lr=lr, beta1=0.9, beta2=0.95, rank=16, gamma=1.0)
    if name == "LieSecant":
        return LieSecantOpt(params, lr=lr, beta1=0.9, beta_w=0.9, precond_lr=0.1, trust_cap=1.0)
    raise ValueError(name)


LR_GRIDS = {
    "AdamW": [3e-3, 1e-2, 3e-2, 1e-1, 3e-1],
    "Muon": [3e-3, 1e-2, 3e-2, 1e-1, 3e-1],
    "NorMuon": [3e-3, 1e-2, 3e-2, 1e-1, 3e-1],
    "Shampoo": [3e-3, 1e-2, 3e-2, 1e-1, 3e-1],
    "CurvPolar": [3e-3, 1e-2, 3e-2, 1e-1, 3e-1],
    "CurvPolar2S": [3e-3, 1e-2, 3e-2, 1e-1, 3e-1],
    "RiccatiRaw": [1e-2, 3e-2, 1e-1, 3e-1, 1.0],
    "RiccatiSoft": [1e-2, 3e-2, 1e-1, 3e-1, 1.0],
    "RiccatiPolar": [3e-3, 1e-2, 3e-2, 1e-1, 3e-1],
    "SubspaceCurv": [3e-3, 1e-2, 3e-2, 1e-1, 3e-1],
    "LieSecant": [1e-2, 3e-2, 1e-1, 3e-1, 1.0],
}


def run_task(task_name: str, opt_name: str, lr: float, steps: int = 400, seed: int = 0):
    g = torch.Generator().manual_seed(seed)

    if task_name in ("quad_clean", "quad_noisy"):
        m, n = 48, 64
        Q_l, _ = torch.linalg.qr(torch.randn(m, m, generator=g))
        Q_r, _ = torch.linalg.qr(torch.randn(n, n, generator=g))
        # Left kappa = 1e3, Right kappa = 1e2 -> combined kappa = 1e5, completely rotated!
        e_l = torch.logspace(0, 3, m)
        e_r = torch.logspace(0, 2, n)
        H_L = (Q_l * e_l.unsqueeze(0)) @ Q_l.mT
        H_R = (Q_r * e_r.unsqueeze(0)) @ Q_r.mT
        W_star = torch.randn(m, n, generator=g) * 0.5
        W = (torch.randn(m, n, generator=g) * 0.5).requires_grad_(True)
        params = [W]
        noise_std = 0.0 if task_name == "quad_clean" else 2.0

        def eval_loss():
            E = W - W_star
            return 0.5 * (E * (H_L @ E @ H_R)).sum() / (m * n)

        def step_loss(step_idx):
            loss = eval_loss()
            loss.backward()
            if noise_std > 0.0:
                W.grad.add_(torch.randn(m, n, generator=g) * (noise_std / math.sqrt(m * n)))
            return float(loss.item())

    elif task_name == "deep_linear":
        # 4-layer deep linear network: W4 @ W3 @ W2 @ W1 -> A (with ill-conditioned spectrum!)
        d = 48
        U, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
        V, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
        s = torch.logspace(0.5, -1.5, d)
        A = (U * s.unsqueeze(0)) @ V.mT
        params = [
            (torch.randn(d, d, generator=g) * (0.4 / math.sqrt(d))).requires_grad_(True)
            for _ in range(4)
        ]

        def eval_loss():
            P = params[3] @ params[2] @ params[1] @ params[0]
            return 0.5 * (P - A).pow(2).mean()

        def step_loss(step_idx):
            loss = eval_loss()
            loss.backward()
            return float(loss.item())

    elif task_name == "matrix_rosenbrock":
        # Coupled non-convex river-valley: rotated Rosenbrock on pairs of matrix entries + ill-conditioned quadratic
        m, n = 32, 64
        Q_l, _ = torch.linalg.qr(torch.randn(m, m, generator=g))
        W = (torch.randn(m, n, generator=g) * 0.5).requires_grad_(True)
        params = [W]

        def eval_loss():
            Z = Q_l.mT @ W  # rotated coordinates so AdamW cannot decouple!
            z_even = Z[0::2, :]
            z_odd = Z[1::2, :]
            # Classic steep curved valley: 100*(z_odd - z_even^2)^2 + (1 - z_even)^2
            return (100.0 * (z_odd - z_even.pow(2)).pow(2) + (1.0 - z_even).pow(2)).mean()

        def step_loss(step_idx):
            loss = eval_loss()
            loss.backward()
            return float(loss.item())

    else:
        raise ValueError(task_name)

    opt = make_optimizers(params, opt_name, lr)
    t0 = time.perf_counter()
    init_loss = float(eval_loss().item())
    hist = [init_loss]
    best_loss = init_loss
    diverged = False

    for step_idx in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss(step_idx)
        opt.step()
        if (step_idx + 1) % 20 == 0 or step_idx == steps - 1:
            with torch.no_grad():
                lv = float(eval_loss().item())
            if not math.isfinite(lv) or lv > 1e12:
                diverged = True
                hist.append(float("inf"))
                break
            hist.append(lv)
            best_loss = min(best_loss, lv)

    elapsed_ms = (time.perf_counter() - t0) * 1e3
    final_loss = float("inf") if diverged else hist[-1]
    return {
        "final": final_loss,
        "best": best_loss,
        "init": init_loss,
        "ms": elapsed_ms,
        "diverged": diverged,
        "hist": hist,
    }


def main():
    torch.set_num_threads(1)
    tasks = ["quad_clean", "quad_noisy", "deep_linear", "matrix_rosenbrock"]
    opts = [
        "AdamW", "Muon", "NorMuon", "Shampoo",
        "CurvPolar", "CurvPolar2S", "RiccatiRaw", "RiccatiSoft", "RiccatiPolar",
        "SubspaceCurv", "LieSecant",
    ]
    all_results = {}

    for task in tasks:
        print(f"\n================ TASK: {task} (400 steps, best of LR grid) ================")
        task_res = {}
        for opt in opts:
            best_run = None
            best_lr = None
            for lr in LR_GRIDS[opt]:
                r = run_task(task, opt, lr, steps=400, seed=0)
                if best_run is None or r["final"] < best_run["final"]:
                    best_run = r
                    best_lr = lr
            task_res[opt] = {"best_lr": best_lr, **best_run}
            ratio = best_run["final"] / max(best_run["init"], 1e-12)
            print(
                f"  {opt:14s} | best_lr={best_lr:<6g} | final={best_run['final']:10.3e} "
                f"| best={best_run['best']:10.3e} | ratio={ratio:9.2e} | {best_run['ms']:6.0f}ms",
                flush=True,
            )
        all_results[task] = task_res

    out_path = Path(__file__).parent / "results_tier1.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved Tier 1 results to {out_path}")


if __name__ == "__main__":
    main()

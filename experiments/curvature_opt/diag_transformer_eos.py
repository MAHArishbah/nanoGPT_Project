"""Diagnostic probe: measures exact per-layer curvature dynamics (psi_l, lam_c*, layer_mult,
weight spectral norm) across all 28 matrices of MiniGPT during training on Shakespeare.

Used to understand WHY EoSMuon beats Muon on Transformers and guide Iteration 7 design!
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import torch

from bench_tier3_transformer import MiniGPT, load_shakespeare, sample_batch
from optimizers import WienerEoSOpt


def main():
    torch.set_num_threads(1)
    tr_toks, va_toks, vocab_size = load_shakespeare()
    torch.manual_seed(0)
    model = MiniGPT(vocab_size=vocab_size, block_size=64, n_layer=4, n_head=4, n_embd=96)

    block_mats = [(pn, p) for pn, p in model.named_parameters() if pn.startswith("blocks.") and p.ndim == 2]
    other_decay = [p for pn, p in model.named_parameters() if not (pn.startswith("blocks.") and p.ndim == 2) and p.ndim >= 2]
    other_nodecay = [p for pn, p in model.named_parameters() if p.ndim < 2]

    groups = [
        {"params": [p for _, p in block_mats], "use_matrix": True, "weight_decay": 0.01},
        {"params": other_decay, "use_matrix": False, "weight_decay": 0.01, "adam_lr": 3e-3},
        {"params": other_nodecay, "use_matrix": False, "weight_decay": 0.0, "adam_lr": 3e-3},
    ]
    opt = WienerEoSOpt(groups, lr=0.015, fixed_lam=None, lam_max=0.6, layer_eos=True, weight_decay=0.01, adam_lr=3e-3)
    tr_rng = np.random.default_rng(100)
    alpha_y = (1.0 - 0.75) / (1.0 + 0.75)

    for step in range(1, 201):
        x, y = sample_batch(tr_toks, 16, 64, tr_rng)
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (50, 150, 200):
            print(f"\n=== Curvature Dynamics Snapshot @ step {step} (train loss={loss.item():.4f}) ===", flush=True)
            print(f"  {'layer':26s} | {'psi_l':>8s} | {'mult':>6s} | {'lam_c*':>6s} | {'||W||_2':>7s}", flush=True)
            for pn, p in block_mats:
                st = opt.state[p]
                desc = st["ema_desc"]
                psi = st["ema_curv"] / desc if desc > 1e-12 else 0.0
                mult = max(0.35, min(1.8, 1.25 / (1.0 + max(psi, -0.4))))
                yb2 = st["ema_yb2"]
                y2 = st["ema_y2"]
                lam_c = max(0.0, min(0.6, (yb2 - alpha_y * y2) / max((1.0 - alpha_y) * yb2, 1e-18))) if yb2 > 1e-18 else 0.0
                smax = float(torch.linalg.svdvals(p.detach().float())[0])
                print(f"  {pn:26s} | {psi:8.4f} | {mult:6.3f} | {lam_c:6.3f} | {smax:7.3f}", flush=True)


if __name__ == "__main__":
    main()

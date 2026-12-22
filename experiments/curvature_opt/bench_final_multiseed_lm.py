"""Gold-Standard Final Multi-Seed & Longer-Horizon NanoGPT Shakespeare LM Validation.

Head-to-head comparison across 3 independent seeds (0, 1, 2) at 500 steps (WSD schedule)
AND constant-LR test (300 steps, no decay crutch!) comparing:
  - AdamW (tuned lr=3e-3)
  - Muon_b0.85 (momentum-tuned baseline, lr=0.015)
  - NorMuon_b0.85 (momentum-tuned 2025/2026 SOTA, lr=0.015)
  - CurvionFast (our hook-free O(mn) curvature-dynamics optimizer, lr=0.015)
  - SpikedGGN_r16 (our ultra-scalable O(dr) Spiked-Covariance Woodbury GGN-Polar, lr=0.015)
  - SpikedGGN_Pure (pure Woodbury GGN-Polar ablation without EoS/RowNorm, lr=0.015)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import torch

from bench_tier3_transformer import run_lm_arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opts", nargs="+", default=["AdamW", "Muon_b0.85", "NorMuon_b0.85", "CurvionFast", "SpikedGGN_r16", "SpikedGGN_r16_Pure"])
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--schedule", choices=["wsd", "constant"], default="wsd")
    ap.add_argument("--out", type=str, default="results_final_multiseed_lm.json")
    args = ap.parse_args()

    torch.set_num_threads(1)
    lrs = {
        "AdamW": 3e-3,
        "Muon_b0.85": 1.5e-2,
        "NorMuon_b0.85": 1.5e-2,
        "CurvionFast": 1.5e-2,
        "CoherEoS_b85": 1.5e-2,
        "GGNMuon_p25": 1.5e-2,
        "SpikedGGN_r16": 1.5e-2,
        "SpikedGGN_v2": 1.5e-2,
        "SpikedGGN_r16_Pure": 1.5e-2,
        "SpikedGGN_r16_f4": 1.5e-2,
    }

    print(
        f"=== FINAL MULTI-SEED NANOGPT VALIDATION ({len(args.seeds)} seeds={args.seeds}, "
        f"steps={args.steps}, sched={args.schedule}) ===",
        flush=True,
    )
    out = {}
    for opt_name in args.opts:
        lr = lrs[opt_name]
        runs = []
        for s in args.seeds:
            r = run_lm_arm(
                opt_name, lr, steps=args.steps, seed=s, schedule=args.schedule,
                n_layer=4, n_embd=96, batch_size=16, block_size=64,
            )
            runs.append(r)
        vals = [r["val"] for r in runs]
        mean_v = sum(vals) / len(vals)
        std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / len(vals))
        ms = sum(r["ms_per_step"] for r in runs) / len(runs)
        opt_ms = sum(r["opt_ms_per_step"] for r in runs) / len(runs)
        mem = runs[0]["mem_ratio"]
        # Mean trajectory across seeds
        n_h = len(runs[0]["val_hist"])
        mean_hist = [round(sum(r["val_hist"][i] for r in runs) / len(runs), 4) for i in range(n_h)]
        out[opt_name] = {
            "lr": lr,
            "mean_val": round(mean_v, 4),
            "std_val": round(std_v, 4),
            "seed_vals": [round(v, 4) for v in vals],
            "mean_hist": mean_hist,
            "ms_per_step": round(ms, 1),
            "opt_ms_per_step": round(opt_ms, 1),
            "mem_ratio": mem,
        }
        print(
            f"  {opt_name:18s} | val={mean_v:.4f} +/- {std_v:.4f} | seeds={[round(v,4) for v in vals]} "
            f"| {ms:5.1f}ms/st (opt {opt_ms:4.1f}ms) | mem={mem:.2f}x | hist={mean_hist}",
            flush=True,
        )

    out_path = Path(__file__).parent / args.out
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved final multi-seed validation to {out_path}", flush=True)


if __name__ == "__main__":
    main()

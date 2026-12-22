"""
Standalone MoE router diagnostic script for saved checkpoints (CPU-friendly).

Usage:
    python router_diag.py --ckpt PATH [--ckpt PATH2 ...] --val PATH/val.bin \
                          [--seqs 4] [--r 4] [--device cpu] [--train-mode]
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from model import GPT
from moe_diag import block_role, collect_router_stats


def inspect_checkpoint(
    ckpt_path: Path,
    val_path: Path,
    seqs: int = 4,
    r: int = 4,
    device: str = "cpu",
    train_mode: bool = False,
):
    """Load one checkpoint, print router weight norms and per-(block, pass) router stats."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True, mmap=True)
    iter_num = ckpt.get("iter_num", "?")
    print(f"\n================ {ckpt_path.name}: step {iter_num} ================")

    model = GPT.from_checkpoint(ckpt).to(device)
    model.train(train_mode)
    cfg = model.config

    print("router weight norms | layer: total  (row min / mean / max)")
    for i, block in enumerate(model.transformer.h):
        if getattr(block, "is_moe", False):
            w = block.mlp.router.weight.detach().float()
            row_n = w.norm(dim=1)
            print(
                f"  L{i:2d} {block_role(cfg, i)}: {w.norm().item():6.3f}  "
                f"({row_n.min().item():.3f} / {row_n.mean().item():.3f} / {row_n.max().item():.3f})"
            )

    val_mm = np.memmap(val_path, dtype=np.uint16, mode="r")
    n_tok = seqs * cfg.block_size
    if len(val_mm) < n_tok:
        raise ValueError(f"{val_path} has {len(val_mm)} tokens, need at least {n_tok} (seqs={seqs} x block_size={cfg.block_size})")
    idx = torch.from_numpy(np.array(val_mm[:n_tok], dtype=np.int64)).view(seqs, cfg.block_size).to(device)

    gamma = float(ckpt.get("config", {}).get("moe_bias_update_rate", 0.001))
    loop_r = r if cfg.loop == "add" else None
    records = collect_router_stats(model, idx, loop_r=loop_r, gamma=gamma)

    mode_str = "train" if train_mode else "eval"
    r_str = f", r={loop_r}" if loop_r is not None else ""
    print(f"router stats ({mode_str}, seqs={seqs}{r_str}, gamma={gamma}, center={cfg.moe_router_center}):")
    print(
        " layer      pass | logit_mean  std  sat% |  mean_s  top1_s   sens | "
        "marg_med  <2g% | bmarg_med b<2g% | capdrop%  1st% | load max/min | bias mean  spread"
    )
    for b_idx, pass_num, st in records:
        print(
            f" L{b_idx:2d} {block_role(cfg, b_idx)} p{pass_num:<2d} | "
            f"{st['logit_mean']:+10.3f} {st['logit_std']:5.3f} {st['sat_pct']:5.1f} | "
            f"{st['mean_s']:7.3f} {st['top1_s']:7.3f} {st['sens']:6.3f} | "
            f"{st['margin_med']:8.4f} {st['small_pct']:5.1f} | "
            f"{st['bmargin_med']:9.4f} {st['bsmall_pct']:5.1f} | "
            f"{st['capdrop_pct']:8.2f} {st['capdrop_first']:5.2f} | "
            f"{st['load_max_mean']:5.2f} / {st['load_min_mean']:4.2f} | "
            f"{st['bias_mean']:+9.3f}  {st['bias_spread']:6.3f}"
        )
    return records


def main(argv=None):
    ap = argparse.ArgumentParser(description="Inspect MoE router health on saved checkpoints.")
    ap.add_argument("--ckpt", action="extend", nargs="+", required=True, help="Checkpoint path(s) to inspect")
    ap.add_argument("--val", required=True, help="Path to val.bin (uint16 tokens)")
    ap.add_argument("--seqs", type=int, default=4, help="Number of validation sequences (default: 4)")
    ap.add_argument("--r", type=int, default=4, help="Loop count for looped models (default: 4)")
    ap.add_argument("--device", type=str, default="cpu", help="Device (default: cpu)")
    ap.add_argument("--train-mode", action="store_true", help="Run model in train mode instead of eval mode")
    args = ap.parse_args(argv)
    for p in args.ckpt:
        inspect_checkpoint(
            Path(p),
            Path(args.val),
            seqs=args.seqs,
            r=args.r,
            device=args.device,
            train_mode=args.train_mode,
        )


if __name__ == "__main__":
    main()

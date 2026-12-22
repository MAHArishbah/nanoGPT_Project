"""2000-iteration WSD training run on the project's real model.py (GPT) Looped-MoE architecture.

Runs head-to-head on identical seed, init weights, token batches, loop r_step sequence,
and WSD LR schedule, comparing:
  - `ggn_muon`: GGNMuon (Scalable Pure-Matmul Kronecker GGN-Polar + RowNorm + JL-16 EoS) + AdamW
  - `muon`:     Production Muon (muon.py) + AdamW

Uses the exact production `model.py` (`GPT`, `GPTConfig`), `muon.py`, `moe_diag.py`, and
`train.py` helpers (`get_lr_and_phase`, `update_expert_bias`) without modifying any file
outside `experiments/`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import types
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

# dataset.py imports tiktoken at top level even though we load Shakespeare char tokens here
try:
    import tiktoken  # noqa: F401
except ImportError:
    sys.modules["tiktoken"] = types.ModuleType("tiktoken")

from config import TrainConfig  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402
from moe_diag import collect_router_stats  # noqa: E402
from muon import build_muon_optimizer  # noqa: E402
from nanogpt_ggn_muon import build_ggn_muon_optimizer  # noqa: E402
from train import get_lr_and_phase, update_expert_bias  # noqa: E402


def load_shakespeare_chars(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = np.fromiter((stoi[ch] for ch in text), dtype=np.int64, count=len(text))
    n_val = max(4096, int(len(data) * 0.1))
    return data[:-n_val], data[-n_val:], stoi, itos


def sample_batch(tokens: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator):
    max_start = len(tokens) - block_size - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([tokens[s : s + block_size] for s in starts])
    y = np.stack([tokens[s + 1 : s + 1 + block_size] for s in starts])
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def evaluate(model: GPT, batches: list[tuple[torch.Tensor, torch.Tensor]], r_list=(1, 2, 4)):
    model.eval()
    by_r = {}
    acc_by_r = {}
    for rv in r_list:
        losses, accs = [], []
        for X, Y in batches:
            logits, loss = model(X, Y, loop_r=rv)
            losses.append(float(loss.item()))
            accs.append(float((logits.argmax(dim=-1) == Y).float().mean().item()))
        by_r[rv] = sum(losses) / len(losses)
        acc_by_r[rv] = sum(accs) / len(accs)
    model.train()
    return by_r, acc_by_r


def run_training(args):
    torch.set_num_threads(args.threads)
    out_dir = HERE / "out_nanogpt_2000" / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)

    train_tok, val_tok, stoi, itos = load_shakespeare_chars(ROOT / "data" / "shakespeare_input.txt")
    vocab_size = len(stoi)

    # Exact production model.py GPT architecture (Run 5/6 Looped MoE with all switches ON)
    gpt_cfg = GPTConfig(
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        block_size=args.block_size,
        vocab_size=vocab_size,
        bias=False,
        dropout=args.dropout,
        norm="rmsnorm",
        pos_emb="rope",
        qk_norm=True,
        value_residual=True,
        mlp="moe",
        n_expert=args.n_expert,
        n_expert_active=2,
        moe_shared_experts=1,
        capacity_factor=1.25,
        moe_balance="aux_free",
        moe_router="sigmoid",
        moe_router_center=True,
        moe_aux_sigmoid_p=True,
        moe_aux_loss_coef=1e-3,
        moe_z_loss_coef=0.0,
        moe_dense_layers=1,
        loop="add",
        loop_prelude=2,
        loop_recur=3,
        loop_coda=1,
        loop_r_infer=2,
    )

    # Matching TrainConfig fields for train.get_lr_and_phase (WSD)
    sched_cfg = TrainConfig(
        learning_rate=args.lr,
        min_lr=args.lr * 0.1,
        lr_schedule="wsd",
        wsd_decay_start=int(0.8 * args.steps),
        warmup_frac=0.05,
        max_iters=args.steps,
    )
    warmup_iters = max(10, int(sched_cfg.warmup_frac * args.steps))
    r_train_list = [1, 2, 3, 4]

    # Deterministic seeding: identical init, batches, val batches, and r_step sequence across arms
    torch.manual_seed(args.seed)
    train_rng = np.random.default_rng(args.seed)
    val_rng = np.random.default_rng(args.seed + 99991)
    loop_rng = np.random.default_rng(args.seed + 424242)

    val_batches = [sample_batch(val_tok, args.batch_size, args.block_size, val_rng) for _ in range(args.eval_batches)]
    diag_idx = torch.stack([val_batches[0][0][i] for i in range(min(8, args.batch_size))])

    model = GPT(gpt_cfg)
    n_params = model.get_num_params()
    n_active = model.get_num_active_params()
    n_moe = sum(1 for b in model.transformer.h if getattr(b, "is_moe", False))

    if args.arm == "ggn_muon":
        optimizer = build_ggn_muon_optimizer(
            model,
            weight_decay=args.weight_decay,
            learning_rate=args.lr,
            betas=(0.9, 0.95),
            device_type="cpu",
            muon_lr=args.muon_lr,
            muon_momentum=args.ggn_beta1,
            muon_weight_decay=args.muon_wd,
            muon_ns_steps=5,
            router_weight_decay=False,
            beta_ggn=0.95,
            power=0.25,
            reg=1e-2,
            update_freq=10,
            scalable=True,
            subsample_tokens=256,
            layer_eos=True,
            row_norm=True,
            jl_rank=16,
            nesterov=True,
        )
    elif args.arm == "muon":
        optimizer = build_muon_optimizer(
            model,
            weight_decay=args.weight_decay,
            learning_rate=args.lr,
            betas=(0.9, 0.95),
            device_type="cpu",
            muon_lr=args.muon_lr,
            muon_momentum=args.muon_beta1,
            muon_weight_decay=args.muon_wd,
            muon_ns_steps=5,
            router_weight_decay=False,
        )
    else:
        raise ValueError(f"Unknown arm: {args.arm}")

    print(
        f"=== ARM {args.arm} | 6L-{args.n_embd}d Looped(2/3/1) MoE({args.n_expert}x2+1s, d1, aux_free sigmoid) | "
        f"params={n_params/1e6:.2f}M (active {n_active/1e6:.2f}M) | "
        f"steps={args.steps} WSD (warmup={warmup_iters}, decay@{sched_cfg.wsd_decay_start}) | "
        f"B={args.batch_size} T={args.block_size} ({args.batch_size*args.block_size} tok/step) | threads={args.threads} ===",
        flush=True,
    )

    curve = []
    best_val = float("inf")
    best_step = -1
    t_start = time.perf_counter()
    t_prev = t_start
    diverged = False

    # Initial eval at step 0
    by_r0, acc_by_r0 = evaluate(model, val_batches)
    curve.append({
        "step": 0,
        "phase": "init",
        "val_loss_r2": round(by_r0[2], 5),
        "val_loss_r4": round(by_r0[4], 5),
        "val_by_r": {str(k): round(v, 5) for k, v in by_r0.items()},
        "acc_r2": round(acc_by_r0[2], 5),
        "elapsed_s": 0.0,
    })
    print(
        f"step    0 eval | val(r=1/2/4)={by_r0[1]:.4f}/{by_r0[2]:.4f}/{by_r0[4]:.4f} | "
        f"acc(r=2)={acc_by_r0[2]*100:.2f}%",
        flush=True,
    )

    t_prev = time.perf_counter()
    train_losses_window = []
    for step in range(1, args.steps + 1):
        lr, phase = get_lr_and_phase(step - 1, sched_cfg, warmup_iters, args.steps)
        lr_mult = lr / sched_cfg.learning_rate if sched_cfg.learning_rate > 0 else 0.0
        for pg in optimizer.param_groups:
            base_lr = pg.get("base_lr")
            pg["lr"] = lr if base_lr is None else base_lr * lr_mult

        r_step = int(loop_rng.choice(r_train_list))
        X, Y = sample_batch(train_tok, args.batch_size, args.block_size, train_rng)

        optimizer.zero_grad(set_to_none=True)
        _, loss, aux = model(X, Y, return_aux=True, loop_r=r_step, loop_bptt=2)
        if not torch.isfinite(loss):
            print(f"DIVERGED at step {step}!", flush=True)
            diverged = True
            break

        (loss + aux["aux_loss"]).backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        load_accum = aux["expert_load"].detach()
        update_expert_bias(model, load_accum, rate=args.bias_gamma, ddp=False, center=True)

        loss_f = float(loss.item())
        train_losses_window.append(loss_f)

        if step % args.log_interval == 0 or step == 1:
            now = time.perf_counter()
            n_win = max(1, len(train_losses_window))
            avg_ms = (now - t_prev) * 1000.0 / (args.log_interval if step > 1 else 1)
            tok_s = (args.batch_size * args.block_size) / max(avg_ms / 1000.0, 1e-6)
            mean_tr = sum(train_losses_window) / n_win
            train_losses_window.clear()
            t_prev = now
            load_ratio = float((load_accum.max(dim=1).values / load_accum.mean(dim=1).clamp(min=1e-6)).mean())
            print(
                f"step {step:4d}/{args.steps} ({phase:6s}) | tr_loss={mean_tr:.4f} | "
                f"lr_m={lr_mult:.3f} | gnorm={grad_norm:.3f} | r={r_step} | "
                f"drop={float(aux['drop_frac'])*100:.1f}% | load={load_ratio:.2f} | "
                f"{avg_ms:.0f}ms/it ({tok_s:.0f} tok/s)",
                flush=True,
            )

        if step % args.eval_interval == 0 or step == sched_cfg.wsd_decay_start or step == args.steps:
            by_r, acc_by_r = evaluate(model, val_batches)
            val_r2 = by_r[2]
            val_r4 = by_r[4]
            if val_r2 < best_val:
                best_val = val_r2
                best_step = step
                torch.save(
                    {
                        "model": model.state_dict(),
                        "model_args": asdict(gpt_cfg),
                        "step": step,
                        "val_loss_r2": val_r2,
                        "val_loss_r4": val_r4,
                        "arm": args.arm,
                    },
                    out_dir / "best.pt",
                )

            # Router health summary via project's moe_diag.py
            rstats = collect_router_stats(model, diag_idx, gamma=args.bias_gamma)
            worst_load = max(s["load_max_mean"] for _, _, s in rstats)
            worst_drop = max(s["capdrop_pct"] for _, _, s in rstats)
            min_s = min(s["mean_s"] for _, _, s in rstats)
            elapsed = time.perf_counter() - t_start

            rec = {
                "step": step,
                "phase": phase,
                "val_loss_r2": round(val_r2, 5),
                "val_loss_r4": round(val_r4, 5),
                "val_by_r": {str(k): round(v, 5) for k, v in by_r.items()},
                "acc_r2": round(acc_by_r[2], 5),
                "acc_r4": round(acc_by_r[4], 5),
                "router_worst_load": round(float(worst_load), 3),
                "router_worst_drop_pct": round(float(worst_drop), 2),
                "router_min_s": round(float(min_s), 3),
                "elapsed_s": round(elapsed, 2),
            }
            curve.append(rec)
            print(
                f"step {step:4d} EVAL | val(r=1/2/4)={by_r[1]:.4f}/{by_r[2]:.4f}/{by_r[4]:.4f} "
                f"(best r=2 {best_val:.4f}@{best_step}) | acc(r=2/4)={acc_by_r[2]*100:.2f}%/{acc_by_r[4]*100:.2f}% | "
                f"router load={worst_load:.2f} drop={worst_drop:.1f}% min_s={min_s:.2f} | "
                f"elapsed={elapsed/60:.1f}m",
                flush=True,
            )
            # Persist incremental results so progress is always on disk
            (out_dir / "metrics.json").write_text(json.dumps({
                "arm": args.arm,
                "ok": not diverged,
                "n_params": n_params,
                "n_active": n_active,
                "best_val_r2": round(best_val, 5),
                "best_step": best_step,
                "curve": curve,
            }, indent=2))
            t_prev = time.perf_counter()

    # Generate a short sample at the end of training
    model.eval()
    prompt_str = "KING:\n"
    prompt_ids = torch.tensor([[stoi.get(c, 0) for c in prompt_str]], dtype=torch.long)
    gen_ids = model.generate(prompt_ids, max_new_tokens=200, temperature=0.8, top_k=20, use_cache=True)
    sample_text = "".join(itos[int(i)] for i in gen_ids[0].tolist())

    total_wall = time.perf_counter() - t_start
    if hasattr(optimizer, "remove_hooks"):
        optimizer.remove_hooks()

    summary = {
        "arm": args.arm,
        "ok": not diverged,
        "args": vars(args),
        "n_params": n_params,
        "n_active": n_active,
        "total_tokens": args.steps * args.batch_size * args.block_size,
        "wall_s": round(total_wall, 2),
        "avg_ms_per_step": round(total_wall * 1000.0 / max(1, args.steps), 1),
        "final_val_r2": curve[-1]["val_loss_r2"],
        "final_val_r4": curve[-1]["val_loss_r4"],
        "final_acc_r2": curve[-1]["acc_r2"],
        "best_val_r2": round(best_val, 5),
        "best_step": best_step,
        "curve": curve,
        "sample": sample_text,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== FINISHED {args.arm} in {total_wall/60:.2f} min ===", flush=True)
    print(
        f"Final val(r=2)={summary['final_val_r2']:.4f} | val(r=4)={summary['final_val_r4']:.4f} | "
        f"best_r2={summary['best_val_r2']:.4f}@{best_step} | acc(r=2)={summary['final_acc_r2']*100:.2f}%",
        flush=True,
    )
    print(f"Sample:\n{sample_text}\n", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("ggn_muon", "muon"), required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=128)
    ap.add_argument("--n-expert", type=int, default=8)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--ggn-beta1", type=float, default=0.85)
    ap.add_argument("--muon-beta1", type=float, default=0.95)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--muon-wd", type=float, default=0.01)
    ap.add_argument("--bias-gamma", type=float, default=0.01)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--eval-interval", type=int, default=100)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--threads", type=int, default=1)
    run_training(ap.parse_args())

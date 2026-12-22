"""
Run 5 router-fix ablation: a scaled-down Run 5 trained with the production train.py on CPU.

Arms (everything else identical: data, seed, model shape, optimizer, schedule):
  OLD : the Run 5 router that failed: all blocks MoE, raw sigmoid logits, gamma 0.01,
        no aux loss, no bias centring
  NEW : the restart fix: dense block 0, per-token logit centring, sigmoid-P aux loss 1e-3,
        gamma 0.003, bias centring (the values in config/train_config.py)
  NEW_NOAUX : NEW with the aux loss off (is the backup loss needed?)

Model: 6 blocks looped 2/3/1 (prelude 2 so the NEW arm still has one MoE prelude block),
n_embd 256, 16 experts top-2 + 1 shared, the production switches (rmsnorm, rope, qk_norm,
value_residual, Muon + WSD with the production LRs, r_train 1-4, bptt 2).

$ python experiments/run5_fix_ablation/run_arm.py OLD [--steps 2000] [--threads 4]
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import train  # noqa: E402
from config import TrainConfig  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"

ARMS = {
    "OLD": dict(
        moe_dense_layers=0, moe_router_center=False, moe_aux_sigmoid_p=False,
        moe_aux_loss_coef=0.0, moe_bias_update_rate=0.01, moe_bias_center=False,
    ),
    "NEW": dict(
        moe_dense_layers=1, moe_router_center=True, moe_aux_sigmoid_p=True,
        moe_aux_loss_coef=1e-3, moe_bias_update_rate=0.003, moe_bias_center=True,
    ),
    # NEW with the faster prototype gamma: the gamma-0.003 NEW arm stalled unbalanced in the
    # recurrent blocks (bias lagging the sharper centred router), stopped at step ~280
    "NEW_G01": dict(
        moe_dense_layers=1, moe_router_center=True, moe_aux_sigmoid_p=True,
        moe_aux_loss_coef=1e-3, moe_bias_update_rate=0.01, moe_bias_center=True,
    ),
    "NEW_NOAUX": dict(
        moe_dense_layers=1, moe_router_center=True, moe_aux_sigmoid_p=True,
        moe_aux_loss_coef=0.0, moe_bias_update_rate=0.003, moe_bias_center=True,
    ),
}


def make_config(arm: str, steps: int) -> TrainConfig:
    base = TrainConfig()
    return replace(
        base,
        out_dir=str(OUT / arm),
        log_interval=10, eval_interval=100, eval_iters=10, ckpt_interval=500,
        init_from="scratch", wandb_log=False,
        data_dir="data", dataset="fineweb_small", train_files="train.bin",
        # 16 x 256 = 4,096 tokens per step as 2 micro-batches of 8 (two arms at batch 16 ran a
        # 16 GB laptop out of memory)
        batch_size=8, block_size=256, total_batch_size=16 * 256,
        n_layer=6, n_head=4, n_embd=256,
        loop="add", loop_prelude=2, loop_recur=3, loop_coda=1, loop_r_infer=2,
        max_iters=steps, wsd_decay_start=int(0.8 * steps),
        lawa_interval=0, save_stable_ckpt=False,
        router_diag=True, router_diag_seqs=8,
        device="cpu", dtype="float32", compile=False, backend="gloo",
        **ARMS[arm],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=sorted(ARMS))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = make_config(a.arm, a.steps)
    print(f"=== arm {a.arm}: {ARMS[a.arm]} | steps {a.steps} | threads {a.threads}", flush=True)
    train.main(cfg)

"""Verify NanoGGNMuon on the project's real model.py GPT architecture and benchmark step times."""

import sys
import time
import types
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import tiktoken  # noqa: F401
except ImportError:
    sys.modules["tiktoken"] = types.ModuleType("tiktoken")

from model import GPT, GPTConfig  # noqa: E402
from muon import build_muon_optimizer  # noqa: E402
from nanogpt_ggn_muon import build_ggn_muon_optimizer  # noqa: E402
from train import update_expert_bias  # noqa: E402


def bench(label: str, cfg: GPTConfig, batch_size: int, grad_accum: int, threads: int, use_ggn: bool):
    torch.set_num_threads(threads)
    torch.manual_seed(42)
    model = GPT(cfg)
    if use_ggn:
        opt = build_ggn_muon_optimizer(
            model, weight_decay=0.1, learning_rate=4e-4, betas=(0.9, 0.95),
            device_type="cpu", muon_lr=0.015, muon_momentum=0.85,
            muon_weight_decay=0.01, muon_ns_steps=5,
        )
    else:
        opt = build_muon_optimizer(
            model, weight_decay=0.1, learning_rate=4e-4, betas=(0.9, 0.95),
            device_type="cpu", muon_lr=0.02, muon_momentum=0.95,
            muon_weight_decay=0.01, muon_ns_steps=5,
        )

    times = []
    losses = []
    for step, r_step in enumerate([2, 3, 2, 4]):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        n_moe = sum(1 for b in model.transformer.h if getattr(b, "is_moe", False))
        load_accum = torch.zeros(n_moe, cfg.n_expert)
        loss_val = 0.0
        for _ in range(grad_accum):
            X = torch.randint(0, cfg.vocab_size, (batch_size, cfg.block_size))
            Y = torch.randint(0, cfg.vocab_size, (batch_size, cfg.block_size))
            _, loss, aux = model(X, Y, return_aux=True, loop_r=r_step, loop_bptt=2)
            loss_val += float(loss.item()) / grad_accum
            load_accum += aux["expert_load"].detach()
            ((loss + aux["aux_loss"]) / grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        update_expert_bias(model, load_accum, rate=0.01, ddp=False, center=True)
        dt = time.perf_counter() - t0
        times.append(dt)
        losses.append(loss_val)

    # Check state_dict roundtrip
    sd = opt.state_dict()
    opt.load_state_dict(sd)
    if hasattr(opt, "remove_hooks"):
        opt.remove_hooks()
    avg_dt = sum(times[1:]) / len(times[1:])
    eta_min = avg_dt * 2000 / 60.0
    print(
        f"[{label}] threads={threads} | avg_step={avg_dt*1000:.1f}ms | "
        f"2000-iter ETA={eta_min:.1f} min | loss={losses[0]:.3f}->{losses[-1]:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    warnings.simplefilter("error")  # fail on any PyTorch hook warning!

    # Config A: exact run_arm.py NEW_G01 (fineweb_small, vocab 50304, 6L-256d, moe16x2+1s, loop 2/3/1)
    cfg_a = GPTConfig(
        n_layer=6, n_head=4, n_embd=256, block_size=256, vocab_size=50304,
        norm="rmsnorm", pos_emb="rope", qk_norm=True, value_residual=True,
        mlp="moe", n_expert=16, n_expert_active=2, moe_shared_experts=1,
        moe_balance="aux_free", moe_router="sigmoid", moe_router_center=True,
        moe_aux_sigmoid_p=True, moe_aux_loss_coef=1e-3, moe_dense_layers=1,
        loop="add", loop_prelude=2, loop_recur=3, loop_coda=1, loop_r_infer=2,
    )
    bench("A_run_arm_GGN", cfg_a, batch_size=8, grad_accum=2, threads=2, use_ggn=True)

    # Config B: same exact GPT arch on fineweb_small with compact batch/width (6L-128d, moe8x2+1s, B=4, T=128)
    cfg_b = GPTConfig(
        n_layer=6, n_head=4, n_embd=128, block_size=128, vocab_size=50304,
        norm="rmsnorm", pos_emb="rope", qk_norm=True, value_residual=True,
        mlp="moe", n_expert=8, n_expert_active=2, moe_shared_experts=1,
        moe_balance="aux_free", moe_router="sigmoid", moe_router_center=True,
        moe_aux_sigmoid_p=True, moe_aux_loss_coef=1e-3, moe_dense_layers=1,
        loop="add", loop_prelude=2, loop_recur=3, loop_coda=1, loop_r_infer=2,
    )
    bench("B_fw128_GGN", cfg_b, batch_size=4, grad_accum=1, threads=1, use_ggn=True)
    bench("B_fw128_Muon", cfg_b, batch_size=4, grad_accum=1, threads=1, use_ggn=False)

    # Config C: exact GPT arch (6L-192d, moe8x2+1s, loop 2/3/1) with char vocab (Shakespeare)
    cfg_c = GPTConfig(
        n_layer=6, n_head=4, n_embd=192, block_size=128, vocab_size=96,
        norm="rmsnorm", pos_emb="rope", qk_norm=True, value_residual=True,
        mlp="moe", n_expert=8, n_expert_active=2, moe_shared_experts=1,
        moe_balance="aux_free", moe_router="sigmoid", moe_router_center=True,
        moe_aux_sigmoid_p=True, moe_aux_loss_coef=1e-3, moe_dense_layers=1,
        loop="add", loop_prelude=2, loop_recur=3, loop_coda=1, loop_r_infer=2,
    )
    bench("C_shk192_GGN", cfg_c, batch_size=16, grad_accum=1, threads=1, use_ggn=True)
    bench("C_shk192_Muon", cfg_c, batch_size=16, grad_accum=1, threads=1, use_ggn=False)

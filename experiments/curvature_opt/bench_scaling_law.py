"""Empirical Memory & Wall-Clock Latency Scaling Law Benchmark across Transformer widths d = 128..2048.

Benchmarks a standard SwiGLU Transformer block (4 d x d attn + 2 4d x d + 1 d x 4d MLP projections)
measuring exact optimizer state memory (ratio to model params) and steady-state ms/step!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import torch
import torch.nn as nn

from baselines import MuonOpt, NorMuonOpt, ExactShampooOpt
from optimizers import PolarGGNOpt, ScalablePolarGGNOpt, SpikedGGNPolarOpt, CurvionOpt


class DummyTransformerBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        h = 4 * d
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.w_gate = nn.Linear(d, h, bias=False)
        self.w_up = nn.Linear(d, h, bias=False)
        self.w_down = nn.Linear(h, d, bias=False)

    def forward(self, x):
        # Lightweight forward exercising every linear layer with realistic activation correlations
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)
        a = self.wo(q + k + v)
        m = self.w_down(torch.nn.functional.silu(self.w_gate(a)) * self.w_up(a))
        return x + m


def state_bytes(opt) -> int:
    tot = 0
    for st in opt.state.values():
        for v in st.values():
            if isinstance(v, torch.Tensor):
                tot += v.numel() * v.element_size()
    return tot


def bench_width(d: int, opt_names: list[str], n_steps: int = 8):
    torch.manual_seed(0)
    # 64 tokens per step (enough to exercise hooks without blowing up CPU fwd time)
    x = torch.randn(64, d)
    res = {}
    for name in opt_names:
        if name in ("Shampoo", "PolarGGN") and d >= 1024:
            res[name] = {"skipped": f"O(d^3) / O(16d^2) prohibitive at d={d}"}
            continue
        model = DummyTransformerBlock(d)
        p_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        groups = [{"params": list(model.parameters()), "use_matrix": True}]

        if name == "AdamW":
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        elif name == "Muon":
            opt = MuonOpt(groups, lr=0.02, momentum=0.85)
        elif name == "NorMuon":
            opt = NorMuonOpt(groups, lr=0.02, momentum=0.85)
        elif name == "Shampoo":
            opt = ExactShampooOpt(groups, lr=0.01, update_freq=10)
        elif name == "PolarGGN":
            opt = PolarGGNOpt(model, groups, lr=0.02, power=0.25, update_freq=10)
        elif name == "GGNMuon_Scal":
            opt = ScalablePolarGGNOpt(model, groups, lr=0.02, power=0.25, update_freq=10, scalable=True)
        elif name == "SpikedGGN_r16":
            opt = SpikedGGNPolarOpt(model, groups, lr=0.02, rank=16, power=0.35, update_freq=4, layer_eos=True, row_norm=True)
        elif name == "SpikedGGN_Pure":
            opt = SpikedGGNPolarOpt(model, groups, lr=0.02, rank=16, power=0.35, update_freq=4, layer_eos=False, row_norm=False)
        elif name == "CurvionFast":
            opt = CurvionOpt(groups, lr=0.02, pre_power=0.5, use_coherence=False, layer_eos=True, row_norm=True)
        else:
            raise ValueError(name)

        # Warmup 2 steps to allocate all optimizer state
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss = model(x).pow(2).mean()
            loss.backward()
            opt.step()

        # Time steady-state optimizer steps
        opt_time = 0.0
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            loss = model(x).pow(2).mean()
            loss.backward()
            t0 = time.perf_counter()
            opt.step()
            opt_time += time.perf_counter() - t0

        mem_ratio = state_bytes(opt) / p_bytes
        ms_step = (opt_time / n_steps) * 1e3
        res[name] = {
            "mem_ratio": round(mem_ratio, 3),
            "opt_ms": round(ms_step, 2),
            "param_MB": round(p_bytes / (1024 ** 2), 2),
            "state_MB": round(state_bytes(opt) / (1024 ** 2), 2),
        }
        if hasattr(opt, "remove_hooks"):
            opt.remove_hooks()
        print(
            f"  d={d:4d} | {name:16s} | mem={mem_ratio:5.2f}x ({res[name]['state_MB']:6.2f} MB / {res[name]['param_MB']:5.2f} MB) "
            f"| opt={ms_step:7.2f} ms/step",
            flush=True,
        )
    return res


def main():
    torch.set_num_threads(1)
    opts = ["AdamW", "Muon", "NorMuon", "Shampoo", "PolarGGN", "GGNMuon_Scal", "SpikedGGN_r16", "SpikedGGN_Pure", "CurvionFast"]
    out = {}
    print("=== TRANSFORMER BLOCK SCALING LAW (Memory Ratio & Step Latency) ===", flush=True)
    for d in [128, 256, 512, 1024]:
        print(f"\n--- Width d={d} (MLP hidden={4*d}) ---", flush=True)
        out[str(d)] = bench_width(d, opts, n_steps=6 if d <= 512 else 4)
    p = Path(__file__).parent / "results_scaling_law.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved scaling law results to {p}", flush=True)


if __name__ == "__main__":
    main()

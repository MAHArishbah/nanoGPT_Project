"""Colab A100 / GPU Benchmark: GGNMuonGPU vs Production Muon on Run 5 NanoGPT (`torch.compile` + bf16).

Designed to be run directly in Google Colab (inside the cloned `nanogpt_project` repo) to answer:
  1. Does GGNMuon work cleanly with `torch.compile`, `bfloat16`, and the exact Run 5 `14L-1024d`
     Looped-MoE architecture (`3/8/3`, `moe16x2+1s`, `d1`, softmax+aux_loss or aux_free)?
  2. What is the exact steady-state step time (ms/step), % overhead vs Muon (<=10% gate),
     compile time, and peak GPU VRAM (GB)?
  3. Does training stay numerically stable (no NaNs, healthy grad norms, clean state_dict roundtrip)?

Key GPU Engineering Fixes Built Into `GGNMuonGPU` (compared to the CPU prototype):
  - ZERO GPU-CPU syncs in `step()`: EoS curvature ratio `ema_curv / ema_desc` and `layer_mult`
    stay as 0-D CUDA tensors (no `float()` or `.item()` calls in the parameter loop).
  - ZERO `torch.compile` graph breaks (Compile-Pure Tap): `compiled_model` NEVER has hooks
    attached. When `grad_accum_steps > 1`, 1 micro-batch every `tap_freq` steps executes on
    `raw_model` (sharing the exact same weights & accumulating real gradients into `p.grad`)
    with GGN capture enabled; the remaining >99% of micro-batches run full-speed `torch.compile`.
  - DDP-safe GGN covariances: automatically `all_reduce`s `A` and `B` across ranks if DDP is active.
  - Pure-matmul `bfloat16` NS5 Polar + TF32 amortized NS inverse-fourth-root (every `update_freq` steps).

Usage in Colab:
  # Full Run 5 config on A100 (40GB or 80GB), 20 timed steps after 5 compile-warmup steps:
  !python experiments/curvature_opt/colab_gpu_benchmark.py --preset run5 --steps 20 --warmup 5

  # Smaller GPU (L4 24GB / T4 16GB) or fast smoke check:
  !python experiments/curvature_opt/colab_gpu_benchmark.py --preset medium --steps 20 --warmup 5

  # Local CPU syntax/sanity verification (takes ~3 seconds):
  python experiments/curvature_opt/colab_gpu_benchmark.py --preset tiny --steps 3 --warmup 1 --no-compile
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

def _find_repo_root() -> Path:
    """Locate nanogpt_project (holding model.py & muon.py) from --repo-dir, cwd, parents, or /content."""
    for i, arg in enumerate(sys.argv):
        if arg == "--repo-dir" and i + 1 < len(sys.argv):
            p = Path(sys.argv[i + 1]).expanduser().resolve()
            if (p / "model.py").exists():
                return p
        elif arg.startswith("--repo-dir="):
            p = Path(arg.split("=", 1)[1]).expanduser().resolve()
            if (p / "model.py").exists():
                return p
    here = Path(__file__).resolve()
    candidates = [Path.cwd(), *here.parents]
    content_dir = Path("/content")
    if content_dir.exists():
        candidates.extend(sorted(content_dir.iterdir()))
    for cand in candidates:
        if cand.is_dir() and (cand / "model.py").exists() and (cand / "muon.py").exists():
            return cand
    raise FileNotFoundError(
        "Could not find model.py & muon.py. Pass --repo-dir /path/to/nanogpt_project or cd into the repo."
    )


ROOT = _find_repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import ExpertLinear, GPT, GPTConfig  # noqa: E402
from muon import (  # noqa: E402
    CombinedOptimizer,
    _muon_fused_spec,
    build_muon_optimizer,
    muon_update_scale,
    partition_muon_params,
)


# ---------------------------------------------------------------------------
# Pure-GPU Linear Algebra Primitives (zero eigendecomposition, zero CPU sync)
# ---------------------------------------------------------------------------

def polar_newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz polar factor; normalizes in fp32 first, iterates in bf16 on CUDA."""
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    X32 = G.float()
    transposed = X32.size(-2) > X32.size(-1)
    if transposed:
        X32 = X32.mT
    # Normalize in exact fp32 BEFORE casting to bf16 (prevents bf16 norm overflow/underflow)
    X32 = X32 / (X32.norm(dim=(-2, -1), keepdim=True) + eps)
    X = X32.to(work_dtype)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    out = (X.mT if transposed else X).float()
    out = torch.where(torch.isfinite(out), out, torch.zeros_like(out))
    return out.to(G.dtype)


def spd_inv_sqrt_ns(M: torch.Tensor, steps: int = 8, eps: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-matmul true cubic Newton-Schulz inverse square root in exact IEEE fp32.

    Uses the exact degree-2 Taylor polynomial of (1 - (1 - A))^{-1/2}:
        Q = (15/8) I - (5/4) A + (3/8) A^2
    which satisfies 0 < A Q^2 <= 1 monotonically on (0, 1] with cubic convergence and ZERO overshoot.
    """
    m = M.size(-1)
    eye = torch.eye(m, device=M.device, dtype=torch.float32)
    M32 = 0.5 * (M.float() + M.float().mT)
    # 1.01x safety margin ensures spectral radius of A <= 0.99 < 1.0 strictly
    s = (torch.minimum(M32.norm(), M32.abs().sum(dim=-1).max()) * 1.01).clamp(min=eps)
    inv_sqrt_s = torch.rsqrt(s)
    A = M32 / s
    P = eye.clone()

    # Exact fp32 only during these amortized (every 10 steps) SPD NS matmuls
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for _ in range(steps):
            Q = 1.875 * eye - 1.25 * A + 0.375 * (A @ A)
            P = P @ Q
            A = Q @ A @ Q
            A = 0.5 * (A + A.mT)

        inv_sqrt = 0.5 * (P + P.mT) * inv_sqrt_s
        sqrt_M = 0.5 * (M32 @ inv_sqrt + inv_sqrt @ M32)
    finally:
        torch.set_float32_matmul_precision(prev_prec)

    inv_sqrt = torch.where(torch.isfinite(inv_sqrt), inv_sqrt, eye)
    sqrt_M = torch.where(torch.isfinite(sqrt_M), sqrt_M, eye)
    return inv_sqrt.to(M.dtype), sqrt_M.to(M.dtype)


def spd_inv_fourth_root_ns(M: torch.Tensor, steps: int = 8, eps: float = 1e-12, max_entry: float = 10.0) -> torch.Tensor:
    """Compute M^{-1/4} purely via two exact-fp32 Newton-Schulz passes (zero eigendecomposition)."""
    inv_sqrt, _ = spd_inv_sqrt_ns(M, steps=steps, eps=eps)
    _, inv_fourth = spd_inv_sqrt_ns(inv_sqrt, steps=max(4, steps - 2), eps=eps)
    # For scale-normalized M_reg = M_norm + reg*I (reg=1e-2), ||M_reg^{-1/4}||_2 <= reg^{-1/4} = 3.162,
    # so every entry must satisfy |X_ij| <= 3.162. Guard against any numerical blowup with zero CPU sync.
    eye = torch.eye(M.size(-1), device=M.device, dtype=inv_fourth.dtype)
    bad = (~torch.isfinite(inv_fourth)).any() | (inv_fourth.abs().max() > max_entry)
    return torch.where(bad, eye, inv_fourth)


# ---------------------------------------------------------------------------
# GPU-Ready GGNMuon (Zero-Sync, Compile-Pure Tap, DDP-Safe)
# ---------------------------------------------------------------------------

class GGNMuonMatrixGPU(torch.optim.Optimizer):
    """GPU-optimized, zero-sync, compile-pure, DDP-safe Kronecker GGN-Polar optimizer."""

    def __init__(
        self,
        raw_model: nn.Module,
        params,
        lr: float = 0.015,
        beta1: float = 0.85,
        beta_ggn: float = 0.95,
        power: float = 0.25,
        reg: float = 1e-2,
        update_freq: int = 10,
        scalable: bool = True,
        subsample_tokens: int = 256,
        layer_eos: bool = True,
        row_norm: bool = True,
        jl_rank: int = 16,
        ns_steps: int = 5,
        nesterov: bool = True,
        weight_decay: float = 0.01,
    ):
        defaults = dict(
            lr=lr,
            beta1=beta1,
            beta_ggn=beta_ggn,
            power=power,
            reg=reg,
            update_freq=update_freq,
            scalable=scalable,
            layer_eos=layer_eos,
            row_norm=row_norm,
            jl_rank=jl_rank,
            ns_steps=ns_steps,
            nesterov=nesterov,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)
        self._sub = subsample_tokens
        self._capture_enabled = False  # toggled ONLY around the eager tap micro-batch
        self._ggn_a_acc: dict[int, list] = {}
        self._ggn_b_acc: dict[int, list] = {}
        self._a_diag: dict[int, bool] = {}
        self._b_diag: dict[int, bool] = {}
        self._shared_jl: dict[tuple[int, int, str], torch.Tensor] = {}
        self._eye_cache: dict[tuple[int, str], torch.Tensor] = {}
        self._hooks: list = []
        self._register_hooks(raw_model, scalable=scalable)

    def set_capture(self, enabled: bool):
        """Enable/disable GGN hook capture (keep False during compiled micro-batches)."""
        self._capture_enabled = enabled

    def _register_hooks(self, raw_model: nn.Module, scalable: bool):
        """Attach hooks to raw_model ONLY (never to torch.compile'd wrapper)."""
        tracked_ids = {id(p) for g in self.param_groups for p in g["params"]}
        sub = self._sub

        for mod in raw_model.modules():
            if isinstance(mod, nn.Linear) and id(mod.weight) in tracked_ids:
                pid = id(mod.weight)
                m_out, n_in = mod.weight.shape
                a_diag = scalable and (n_in > m_out)
                b_diag = scalable and (m_out > n_in)
                self._a_diag[pid] = a_diag
                self._b_diag[pid] = b_diag

                def fwd_hook_2d(m, inp, out, _pid=pid, _ad=a_diag, _bd=b_diag):
                    if not (self._capture_enabled and m.training and torch.is_grad_enabled()):
                        return
                    with torch.amp.autocast(device_type=inp[0].device.type, enabled=False):
                        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                        if x.size(0) > sub:
                            x = x[:: max(1, x.size(0) // sub)]
                        cov_a = (x * x).mean(dim=0) if _ad else (x.mT @ x) / max(1, x.size(0))
                    acc = self._ggn_a_acc.get(_pid)
                    if acc is None:
                        self._ggn_a_acc[_pid] = [cov_a, 1]
                    else:
                        acc[0].add_(cov_a)
                        acc[1] += 1

                    if out.requires_grad:
                        def _grad_hook_2d(go, __pid=_pid, __bd=_bd):
                            with torch.amp.autocast(device_type=go.device.type, enabled=False):
                                g2 = go.detach().float().reshape(-1, go.shape[-1])
                                if g2.size(0) > sub:
                                    g2 = g2[:: max(1, g2.size(0) // sub)]
                                cov_b = (g2 * g2).mean(dim=0) if __bd else (g2.mT @ g2) / max(1, g2.size(0))
                            acc_b = self._ggn_b_acc.get(__pid)
                            if acc_b is None:
                                self._ggn_b_acc[__pid] = [cov_b, 1]
                            else:
                                acc_b[0].add_(cov_b)
                                acc_b[1] += 1

                        out.register_hook(_grad_hook_2d)

                self._hooks.append(mod.register_forward_hook(fwd_hook_2d))

            elif isinstance(mod, ExpertLinear) and id(mod.weight) in tracked_ids:
                pid = id(mod.weight)
                self._a_diag[pid] = True
                self._b_diag[pid] = True

                def fwd_hook_3d(m, inp, out, _pid=pid):
                    if not (self._capture_enabled and m.training and torch.is_grad_enabled()):
                        return
                    with torch.amp.autocast(device_type=inp[0].device.type, enabled=False):
                        x = inp[0].detach().float()
                        active = (x.abs().sum(dim=-1, keepdim=True) > 0).float()
                        denom = active.sum(dim=1).clamp(min=1.0)
                        cov_a = (x * x).sum(dim=1) / denom
                    acc = self._ggn_a_acc.get(_pid)
                    if acc is None:
                        self._ggn_a_acc[_pid] = [cov_a, 1]
                    else:
                        acc[0].add_(cov_a)
                        acc[1] += 1

                    if out.requires_grad:
                        def _grad_hook_3d(go, __pid=_pid, _denom=denom):
                            with torch.amp.autocast(device_type=go.device.type, enabled=False):
                                g3 = go.detach().float()
                                cov_b = (g3 * g3).sum(dim=1) / _denom
                            acc_b = self._ggn_b_acc.get(__pid)
                            if acc_b is None:
                                self._ggn_b_acc[__pid] = [cov_b, 1]
                            else:
                                acc_b[0].add_(cov_b)
                                acc_b[1] += 1

                        out.register_hook(_grad_hook_3d)

                self._hooks.append(mod.register_forward_hook(fwd_hook_3d))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._ggn_a_acc.clear()
        self._ggn_b_acc.clear()

    def _get_jl_matrix(self, dim: int, k: int, device: torch.device) -> torch.Tensor:
        key = (dim, k, str(device))
        if key not in self._shared_jl:
            gen = torch.Generator(device="cpu").manual_seed(303 + dim * 31 + k)
            R = (torch.randint(0, 2, (dim, k), generator=gen).float() * 2.0 - 1.0) / math.sqrt(k)
            self._shared_jl[key] = R.to(device)
        return self._shared_jl[key]

    def _get_eye(self, n: int, device: torch.device) -> torch.Tensor:
        key = (n, str(device))
        if key not in self._eye_cache:
            self._eye_cache[key] = torch.eye(n, device=device, dtype=torch.float32)
        return self._eye_cache[key]

    @staticmethod
    def _polar_with_fused_splits(
        M: torch.Tensor, fused_splits: int, fused_dim: int, ns_steps: int
    ) -> torch.Tensor:
        if fused_splits > 1:
            chunks = [
                polar_newton_schulz5(c.contiguous(), steps=ns_steps).float()
                for c in M.chunk(fused_splits, dim=fused_dim)
            ]
            return torch.cat(chunks, dim=fused_dim)
        return polar_newton_schulz5(M, steps=ns_steps).float()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        ddp_on = dist.is_available() and dist.is_initialized()
        world_size = dist.get_world_size() if ddp_on else 1

        try:
            for group in self.param_groups:
                lr = group["lr"]
                b1 = group["beta1"]
                bggn = group["beta_ggn"]
                power = group["power"]
                reg = group["reg"]
                freq = group["update_freq"]
                layer_eos = group["layer_eos"]
                row_norm = group["row_norm"]
                jl_rank = group["jl_rank"]
                ns_steps = group["ns_steps"]
                nesterov = group["nesterov"]
                wd = group["weight_decay"]
                fused_splits = group.get("fused_splits", 1)
                fused_dim = group.get("fused_dim", -2)

                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    g32 = g.float()
                    dev = g.device
                    pid = id(p)
                    is_3d = p.ndim == 3
                    a_diag = self._a_diag.get(pid, is_3d)
                    b_diag = self._b_diag.get(pid, is_3d)
                    acc_a = self._ggn_a_acc.get(pid)
                    acc_b = self._ggn_b_acc.get(pid)
                    has_a = acc_a is not None
                    has_b = acc_b is not None

                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["ggn_updates"] = 0
                        st["M"] = torch.zeros_like(g32)
                        if is_3d:
                            E, d_in, d_out = g32.shape
                            st["A_ema"] = torch.zeros((E, d_in), device=dev)
                            st["A_inv"] = torch.ones((E, d_in), device=dev)
                            st["B_ema"] = torch.zeros((E, d_out), device=dev)
                            st["B_inv"] = torch.ones((E, d_out), device=dev)
                            if layer_eos:
                                k = min(jl_rank, d_out)
                                st["S_jl"] = torch.zeros((E, d_in, k), device=dev)
                                st["Y_jl"] = torch.zeros((E, d_in, k), device=dev)
                                st["ema_curv"] = torch.zeros((), device=dev)
                                st["ema_desc"] = torch.zeros((), device=dev)
                            if row_norm:
                                st["v_row"] = torch.zeros((E, 1, d_out), device=dev)
                        else:
                            m_out, n_in = g32.shape
                            st["A_ema"] = (
                                torch.zeros(n_in, device=dev)
                                if a_diag
                                else torch.zeros((n_in, n_in), device=dev)
                            )
                            st["A_inv"] = (
                                torch.ones(n_in, device=dev)
                                if a_diag
                                else torch.eye(n_in, device=dev)
                            )
                            st["B_ema"] = (
                                torch.zeros(m_out, device=dev)
                                if b_diag
                                else torch.zeros((m_out, m_out), device=dev)
                            )
                            st["B_inv"] = (
                                torch.ones(m_out, device=dev)
                                if b_diag
                                else torch.eye(m_out, device=dev)
                            )
                            if layer_eos:
                                k = min(jl_rank, n_in)
                                st["S_jl"] = torch.zeros((m_out, k), device=dev)
                                st["Y_jl"] = torch.zeros((m_out, k), device=dev)
                                st["ema_curv"] = torch.zeros((), device=dev)
                                st["ema_desc"] = torch.zeros((), device=dev)
                            if row_norm:
                                st["v_row"] = torch.zeros((m_out, 1), device=dev)

                    st["step"] += 1
                    t = st["step"]

                    # 1. Cross-layer JL-16 secant EoS ratio — 100% on-device, ZERO GPU-CPU syncs!
                    layer_mult_t = None
                    if layer_eos and t > 1:
                        last_dim = g32.shape[-1]
                        k = min(jl_rank, last_dim)
                        R = self._get_jl_matrix(last_dim, k, dev)
                        M_prev_hat = st["M"] / (1.0 - b1 ** (t - 1))
                        Y = g32 - M_prev_hat
                        st["Y_jl"].mul_(0.75).add_(Y @ R, alpha=0.25)
                        if t > 2:
                            Y_jl_hat = st["Y_jl"] / (1.0 - 0.75 ** (t - 1))
                            S_jl = st["S_jl"]
                            curv_pen = (Y_jl_hat * S_jl).sum()
                            desc = (((-M_prev_hat) @ R) * S_jl).sum().abs()
                            st["ema_curv"].mul_(0.9).add_(curv_pen, alpha=0.1)
                            st["ema_desc"].mul_(0.9).add_(desc, alpha=0.1)
                            psi = st["ema_curv"] / st["ema_desc"].clamp(min=1e-12)
                            raw_mult = (1.35 / (1.0 + psi.clamp(min=-0.3))).clamp(min=0.35, max=1.6)
                            layer_mult_t = torch.where(st["ema_desc"] > 1e-12, raw_mult, torch.ones_like(raw_mult))

                    # 2. Nesterov momentum
                    st["M"].mul_(b1).add_(g32, alpha=1.0 - b1)
                    M_hat = st["M"] / (1.0 - b1 ** t)
                    M_in = (1.0 - b1) * g32 + b1 * M_hat if nesterov else M_hat

                    # 3. True GGN covariance EMA update (only when a tap captured stats this step)
                    got_stats = has_a or has_b
                    if got_stats:
                        st["ggn_updates"] += 1
                        if has_a:
                            cov_a = acc_a[0] / acc_a[1]
                            if ddp_on:
                                dist.all_reduce(cov_a, op=dist.ReduceOp.SUM)
                                cov_a.div_(world_size)
                            st["A_ema"].mul_(bggn).add_(cov_a, alpha=1.0 - bggn)
                        if has_b:
                            cov_b = acc_b[0] / acc_b[1]
                            if ddp_on:
                                dist.all_reduce(cov_b, op=dist.ReduceOp.SUM)
                                cov_b.div_(world_size)
                            st["B_ema"].mul_(bggn).add_(cov_b, alpha=1.0 - bggn)

                    # 4. Amortized inverse-fourth-root refresh (scale-normalized -> O(1) strictly in [0, reg^-p]!)
                    # Because Polar(c * M) == Polar(M), normalizing A_hat & B_hat by their mean diagonal
                    # before adding reg*I is 100% mathematically identical and prevents B_inv ~ 1e4 blowup!
                    gu = st["ggn_updates"]
                    if gu > 0 and ((got_stats and gu == 1) or (t % freq == 0)):
                        bc = 1.0 - bggn ** gu
                        A_hat = st["A_ema"] / bc
                        if is_3d:
                            mean_a = A_hat.mean(dim=-1, keepdim=True)
                            A_norm = torch.where(
                                mean_a > 1e-30, A_hat / mean_a.clamp(min=1e-30), torch.ones_like(A_hat)
                            )
                            st["A_inv"] = (A_norm + reg).pow(-power)
                        elif a_diag:
                            mean_a = A_hat.mean()
                            A_norm = torch.where(
                                mean_a > 1e-30, A_hat / mean_a.clamp(min=1e-30), torch.ones_like(A_hat)
                            )
                            st["A_inv"] = (A_norm + reg).pow(-power)
                        else:
                            eye_a = self._get_eye(g32.shape[-1], dev)
                            mean_a = A_hat.diagonal().mean()
                            A_norm = torch.where(
                                mean_a > 1e-30, A_hat / mean_a.clamp(min=1e-30), eye_a
                            )
                            A_reg = A_norm + reg * eye_a
                            st["A_inv"] = (
                                spd_inv_sqrt_ns(A_reg, steps=8)[0]
                                if power >= 0.4
                                else spd_inv_fourth_root_ns(A_reg, steps=8)
                            )

                        B_hat = st["B_ema"] / bc
                        if is_3d:
                            mean_b = B_hat.mean(dim=-1, keepdim=True)
                            B_norm = torch.where(
                                mean_b > 1e-30, B_hat / mean_b.clamp(min=1e-30), torch.ones_like(B_hat)
                            )
                            st["B_inv"] = (B_norm + reg).pow(-power)
                        elif b_diag:
                            mean_b = B_hat.mean()
                            B_norm = torch.where(
                                mean_b > 1e-30, B_hat / mean_b.clamp(min=1e-30), torch.ones_like(B_hat)
                            )
                            st["B_inv"] = (B_norm + reg).pow(-power)
                        else:
                            eye_b = self._get_eye(g32.shape[-2], dev)
                            mean_b = B_hat.diagonal().mean()
                            B_norm = torch.where(
                                mean_b > 1e-30, B_hat / mean_b.clamp(min=1e-30), eye_b
                            )
                            B_reg = B_norm + reg * eye_b
                            st["B_inv"] = (
                                spd_inv_sqrt_ns(B_reg, steps=8)[0]
                                if power >= 0.4
                                else spd_inv_fourth_root_ns(B_reg, steps=8)
                            )

                    # 5. Pre-polar GGN whitening (strictly inside Polar -> Spectral-Ceiling Law)
                    M_pre = M_in
                    if gu > 0:
                        if is_3d:
                            M_pre = M_pre * st["A_inv"].unsqueeze(-1) * st["B_inv"].unsqueeze(-2)
                        else:
                            M_pre = (
                                M_pre * st["B_inv"].unsqueeze(1)
                                if b_diag
                                else (st["B_inv"] @ M_pre)
                            )
                            M_pre = (
                                M_pre * st["A_inv"].unsqueeze(0)
                                if a_diag
                                else (M_pre @ st["A_inv"])
                            )

                    # 6. Quintic NS5 Polar (bf16 on CUDA, respecting fused splits)
                    O = self._polar_with_fused_splits(M_pre, fused_splits, fused_dim, ns_steps)

                    # 7. Post-polar neuron RMS balancing
                    if row_norm:
                        if is_3d:
                            row_energy = (O * O).mean(dim=-2, keepdim=True)
                            st["v_row"].mul_(0.95).add_(row_energy, alpha=0.05)
                            v_hat = st["v_row"] / (1.0 - 0.95 ** t)
                            un = O / (v_hat.sqrt() + 1e-8)
                            o_norm = O.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
                            u_norm = un.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
                            O = un * (o_norm / u_norm)
                        else:
                            row_energy = (O * O).mean(dim=-1, keepdim=True)
                            st["v_row"].mul_(0.95).add_(row_energy, alpha=0.05)
                            v_hat = st["v_row"] / (1.0 - 0.95 ** t)
                            un = O / (v_hat.sqrt() + 1e-8)
                            O = un * (O.norm().clamp(min=1e-12) / un.norm().clamp(min=1e-12))

                    # 8. Layout-aware step scaling + decoupled WD
                    sub_shape = list(p.shape)
                    if fused_splits > 1:
                        sub_shape[fused_dim] //= fused_splits
                    scale = muon_update_scale(p.ndim, sub_shape)
                    step_scale = -(lr * scale) if layer_mult_t is None else -(lr * scale) * layer_mult_t
                    dW = step_scale * O

                    if layer_eos:
                        last_dim = g32.shape[-1]
                        k = min(jl_rank, last_dim)
                        R = self._get_jl_matrix(last_dim, k, dev)
                        st["S_jl"].mul_(b1).add_(dW @ R)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(dW.to(p.dtype))
        finally:
            self._ggn_a_acc.clear()
            self._ggn_b_acc.clear()

        return loss


def build_ggn_muon_gpu_optimizer(
    raw_model: nn.Module,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float],
    device_type: str,
    muon_lr: float = 0.015,
    muon_momentum: float = 0.85,
    muon_weight_decay: float = 0.01,
    muon_ns_steps: int = 5,
    router_weight_decay: bool = True,
    update_freq: int = 10,
) -> CombinedOptimizer:
    muon_params, adam_decay, adam_nodecay = partition_muon_params(
        raw_model, router_weight_decay=router_weight_decay
    )
    muon_ids = {id(p) for p in muon_params}
    by_spec: dict[tuple[int, int], list[torch.nn.Parameter]] = {}
    for name, p in raw_model.named_parameters():
        if p.requires_grad and id(p) in muon_ids:
            by_spec.setdefault(_muon_fused_spec(name, p, raw_model), []).append(p)
    muon_groups = [
        {
            "params": ps,
            "lr": muon_lr,
            "base_lr": muon_lr,
            "weight_decay": muon_weight_decay,
            "fused_splits": splits,
            "fused_dim": dim,
        }
        for (splits, dim), ps in by_spec.items()
    ]
    ggn_opt = GGNMuonMatrixGPU(
        raw_model,
        muon_groups,
        lr=muon_lr,
        beta1=muon_momentum,
        beta_ggn=0.95,
        power=0.25,
        reg=1e-2,
        update_freq=update_freq,
        scalable=True,
        subsample_tokens=256,
        layer_eos=True,
        row_norm=True,
        jl_rank=16,
        ns_steps=muon_ns_steps,
        nesterov=True,
        weight_decay=muon_weight_decay,
    )
    adam_groups = [
        {"params": adam_decay, "weight_decay": weight_decay, "base_lr": learning_rate},
        {"params": adam_nodecay, "weight_decay": 0.0, "base_lr": learning_rate},
    ]
    fused_ok = "fused" in inspect.signature(torch.optim.AdamW).parameters and device_type == "cuda"
    adam_opt = torch.optim.AdamW(
        adam_groups, lr=learning_rate, betas=betas, **({"fused": True} if fused_ok else {})
    )
    combined = CombinedOptimizer([ggn_opt, adam_opt])
    combined.ggn_opt = ggn_opt
    combined.remove_hooks = ggn_opt.remove_hooks
    return combined


# ---------------------------------------------------------------------------
# Presets (Run 5 A100, Medium L4/T4, Tiny CPU Sanity)
# ---------------------------------------------------------------------------

def make_preset(name: str, router: str) -> tuple[GPTConfig, int, int]:
    """Return (GPTConfig, micro_batch_size, grad_accum_steps)."""
    if router == "softmax":
        router_kw = dict(
            moe_balance="aux_loss",
            moe_router="softmax",
            moe_router_center=False,
            moe_aux_sigmoid_p=False,
            moe_aux_loss_coef=0.01,
            moe_z_loss_coef=0.001,
            moe_dense_layers=1,
        )
    else:
        router_kw = dict(
            moe_balance="aux_free",
            moe_router="sigmoid",
            moe_router_center=True,
            moe_aux_sigmoid_p=True,
            moe_aux_loss_coef=1e-3,
            moe_z_loss_coef=0.0,
            moe_dense_layers=1,
        )

    if name == "run5":
        # Exact production Run 5 config from config/train_config.py (14L-1024d, 3/8/3, 16x2+1s, 524k tok/step)
        cfg = GPTConfig(
            n_layer=14, n_head=16, n_embd=1024, block_size=1024, vocab_size=50304,
            bias=True, dropout=0.0, norm="rmsnorm", pos_emb="rope",
            qk_norm=True, value_residual=True,
            mlp="moe", n_expert=16, n_expert_active=2, moe_shared_experts=1,
            capacity_factor=1.25,
            loop="add", loop_prelude=3, loop_recur=8, loop_coda=3, loop_r_infer=2,
            **router_kw,
        )
        return cfg, 16, 32  # 16*1024*32 = 524,288 tokens/step (safe on 40GB & 80GB A100)
    if name == "run5_fast":
        # Same exact 14L-1024d Run 5 model, 4 micro-batches/step for ultra-fast 20-step Colab A/B
        cfg = GPTConfig(
            n_layer=14, n_head=16, n_embd=1024, block_size=1024, vocab_size=50304,
            bias=True, dropout=0.0, norm="rmsnorm", pos_emb="rope",
            qk_norm=True, value_residual=True,
            mlp="moe", n_expert=16, n_expert_active=2, moe_shared_experts=1,
            capacity_factor=1.25,
            loop="add", loop_prelude=3, loop_recur=8, loop_coda=3, loop_r_infer=2,
            **router_kw,
        )
        return cfg, 8, 4  # 32,768 tokens/step (fast A100/L4 check on exact 14L-1024d weights)
    if name == "medium":
        # Fits easily on T4 (16GB) or L4 (24GB): 6L-512d Looped-MoE
        cfg = GPTConfig(
            n_layer=6, n_head=8, n_embd=512, block_size=512, vocab_size=50304,
            bias=True, dropout=0.0, norm="rmsnorm", pos_emb="rope",
            qk_norm=True, value_residual=True,
            mlp="moe", n_expert=16, n_expert_active=2, moe_shared_experts=1,
            capacity_factor=1.25,
            loop="add", loop_prelude=2, loop_recur=3, loop_coda=1, loop_r_infer=2,
            **router_kw,
        )
        return cfg, 8, 4
    if name == "tiny":
        # Fast CPU sanity preset
        cfg = GPTConfig(
            n_layer=6, n_head=4, n_embd=64, block_size=64, vocab_size=256,
            bias=False, dropout=0.0, norm="rmsnorm", pos_emb="rope",
            qk_norm=True, value_residual=True,
            mlp="moe", n_expert=4, n_expert_active=2, moe_shared_experts=1,
            capacity_factor=1.25,
            loop="add", loop_prelude=2, loop_recur=3, loop_coda=1, loop_r_infer=2,
            **router_kw,
        )
        return cfg, 4, 2
    raise ValueError(f"Unknown preset: {name}")


# ---------------------------------------------------------------------------
# Single-Arm Benchmark Runner
# ---------------------------------------------------------------------------

def run_arm(
    arm_name: str,
    cfg: GPTConfig,
    micro_bs: int,
    grad_accum: int,
    warmup_steps: int,
    timed_steps: int,
    use_compile: bool,
    device: str,
    tap_freq: int = 10,
    update_freq: int = 10,
    fixed_r: int | None = None,
) -> dict:
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    use_bf16 = device_type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    )

    if device_type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    torch.manual_seed(1337)
    r_rng = np.random.default_rng(1337 + 424242)
    r_choices = [1, 2, 3, 4]

    raw_model = GPT(cfg).to(device)
    n_params = raw_model.get_num_params()
    n_active = raw_model.get_num_active_params()

    is_ggn = arm_name.startswith("ggn")
    if is_ggn:
        optimizer = build_ggn_muon_gpu_optimizer(
            raw_model,
            weight_decay=0.1,
            learning_rate=4e-4,
            betas=(0.9, 0.95),
            device_type=device_type,
            muon_lr=0.015,
            muon_momentum=0.85,
            muon_weight_decay=0.01,
            muon_ns_steps=5,
            router_weight_decay=True,
            update_freq=update_freq,
        )
    else:
        optimizer = build_muon_optimizer(
            raw_model,
            weight_decay=0.1,
            learning_rate=4e-4,
            betas=(0.9, 0.95),
            device_type=device_type,
            muon_lr=0.02,
            muon_momentum=0.95,
            muon_weight_decay=0.01,
            muon_ns_steps=5,
            router_weight_decay=True,
        )

    if use_compile:
        torch._dynamo.reset()
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 16)
        compiled_model = torch.compile(raw_model)
    else:
        compiled_model = raw_model

    # Pre-generate synthetic batches on device to measure pure model + optimizer speed (no I/O noise)
    torch.manual_seed(999)
    n_pool = 8
    pool_x = [torch.randint(0, cfg.vocab_size, (micro_bs, cfg.block_size), device=device) for _ in range(n_pool)]
    pool_y = [torch.randint(0, cfg.vocab_size, (micro_bs, cfg.block_size), device=device) for _ in range(n_pool)]

    total_steps = warmup_steps + timed_steps
    warmup_times = []
    timed_times = []
    losses = []
    gnorms = []
    tap_count = 0

    for step in range(1, total_steps + 1):
        r_step = fixed_r if fixed_r is not None else int(r_rng.choice(r_choices))
        do_tap = is_ggn and (step == 1 or (step % tap_freq == 0))
        if do_tap:
            tap_count += 1

        if device_type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for m in range(grad_accum):
            idx = (step * grad_accum + m) % n_pool
            X, Y = pool_x[idx], pool_y[idx]

            # Compile-Pure Tap: run ONLY the last micro-batch on raw_model when tapping GGN stats
            use_raw_tap = do_tap and (m == grad_accum - 1)
            if is_ggn:
                optimizer.ggn_opt.set_capture(use_raw_tap)
            fwd_model = raw_model if use_raw_tap else compiled_model

            with autocast_ctx:
                _, loss, aux = fwd_model(X, Y, return_aux=True, loop_r=r_step, loop_bptt=2)
                total_loss = (loss + aux["aux_loss"]) / grad_accum
            total_loss.backward()
            loss_accum += float(loss.detach()) / grad_accum

        if is_ggn:
            optimizer.ggn_opt.set_capture(False)

        gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0))
        optimizer.step()

        if device_type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        if not math.isfinite(loss_accum) or not math.isfinite(gnorm):
            raise RuntimeError(f"[{arm_name}] Non-finite loss={loss_accum} or gnorm={gnorm} at step {step}")

        losses.append(loss_accum)
        gnorms.append(gnorm)
        if step <= warmup_steps:
            warmup_times.append(dt)
        else:
            timed_times.append(dt)

    # Verify optimizer state_dict roundtrip (critical for train.py resume!)
    sd = optimizer.state_dict()
    optimizer.load_state_dict(sd)
    del sd

    peak_mem_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if device_type == "cuda" else 0.0
    )

    if hasattr(optimizer, "remove_hooks"):
        optimizer.remove_hooks()

    result = {
        "arm": arm_name,
        "n_params_M": round(n_params / 1e6, 2),
        "n_active_M": round(n_active / 1e6, 2),
        "warmup_total_s": round(sum(warmup_times), 2),
        "mean_step_ms": round(1000.0 * sum(timed_times) / max(1, len(timed_times)), 1),
        "median_step_ms": round(1000.0 * float(np.median(timed_times)), 1),
        "tokens_per_sec": round((micro_bs * cfg.block_size * grad_accum) / (sum(timed_times) / max(1, len(timed_times))), 0),
        "peak_vram_gb": round(peak_mem_gb, 2),
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "gnorm_end": round(gnorms[-1], 3),
        "tap_steps": tap_count,
        "ok": True,
    }

    del compiled_model, raw_model, optimizer, pool_x, pool_y
    gc.collect()
    if device_type == "cuda":
        torch.cuda.empty_cache()

    return result


def main():
    ap = argparse.ArgumentParser(description="Colab GPU Benchmark: GGNMuonGPU vs Muon + torch.compile")
    ap.add_argument("--repo-dir", type=str, default="", help="Path to nanogpt_project (auto-detected if omitted)")
    ap.add_argument("--preset", choices=("run5", "run5_fast", "medium", "tiny"), default="run5_fast")
    ap.add_argument("--router", choices=("softmax", "sigmoid"), default="softmax")
    ap.add_argument("--steps", type=int, default=20, help="Number of timed steady-state steps")
    ap.add_argument("--warmup", type=int, default=5, help="Warmup/compile steps before timing")
    ap.add_argument("--micro-bs", type=int, default=0, help="Override micro batch size (0 = preset default)")
    ap.add_argument("--grad-accum", type=int, default=0, help="Override grad accum steps (0 = preset default)")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    ap.add_argument("--fixed-r", type=int, default=2, help="Fix loop r for cleaner step timing (0 = random 1..4)")
    ap.add_argument("--out", type=str, default="", help="Optional path to save JSON report")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_compile = (not args.no_compile) and (device == "cuda")
    torch.set_float32_matmul_precision("high")
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {gpu_name} ({vram_gb:.1f} GB) | PyTorch {torch.__version__} | bf16={torch.cuda.is_bf16_supported()} | compile={use_compile}")
    else:
        torch.set_num_threads(1)
        print(f"Device: CPU | PyTorch {torch.__version__} | compile={use_compile}")

    cfg, micro_bs, grad_accum = make_preset(args.preset, args.router)
    if args.micro_bs > 0:
        micro_bs = args.micro_bs
    if args.grad_accum > 0:
        grad_accum = args.grad_accum
    fixed_r = args.fixed_r if args.fixed_r > 0 else None

    tok_per_step = micro_bs * cfg.block_size * grad_accum
    print(
        f"Preset: {args.preset} ({args.router} router) | {cfg.n_layer}L-{cfg.n_embd}d loop({cfg.loop_prelude}/{cfg.loop_recur}/{cfg.loop_coda}) "
        f"moe{cfg.n_expert}x{cfg.n_expert_active}+{cfg.moe_shared_experts}s | "
        f"micro_bs={micro_bs} x T={cfg.block_size} x accum={grad_accum} = {tok_per_step:,} tok/step | "
        f"warmup={args.warmup} timed={args.steps} fixed_r={fixed_r}\n",
        flush=True,
    )

    arms = [
        ("muon", dict(tap_freq=10, update_freq=10)),
        ("ggn_tap10", dict(tap_freq=10, update_freq=10)),
        ("ggn_tap1", dict(tap_freq=1, update_freq=10)),
    ]

    results = []
    for arm_name, kw in arms:
        print(f"--- Running arm: {arm_name} ---", flush=True)
        res = run_arm(
            arm_name,
            cfg,
            micro_bs,
            grad_accum,
            args.warmup,
            args.steps,
            use_compile=use_compile,
            device=device,
            fixed_r=fixed_r,
            **kw,
        )
        results.append(res)
        print(
            f"[{arm_name:9s}] mean={res['mean_step_ms']:7.1f}ms | med={res['median_step_ms']:7.1f}ms | "
            f"{res['tokens_per_sec']:8.0f} tok/s | VRAM={res['peak_vram_gb']:5.2f}GB | "
            f"warmup={res['warmup_total_s']:5.1f}s | loss={res['loss_start']:.3f}->{res['loss_end']:.3f}\n",
            flush=True,
        )

    base = results[0]
    print("=" * 88)
    print(f"{'Arm':<12} {'Mean ms/it':>11} {'Overhead':>10} {'Tok/s':>10} {'Peak VRAM':>11} {'Delta VRAM':>11} {'Gate (<=10%)':>13}")
    print("-" * 88)
    for r in results:
        ov = 100.0 * (r["mean_step_ms"] / base["mean_step_ms"] - 1.0)
        dv = r["peak_vram_gb"] - base["peak_vram_gb"]
        gate = "BASELINE" if r is base else ("PASS" if ov <= 10.0 else "FAIL (>10%)")
        print(
            f"{r['arm']:<12} {r['mean_step_ms']:>10.1f}ms {ov:>+9.2f}% {r['tokens_per_sec']:>10.0f} "
            f"{r['peak_vram_gb']:>9.2f}GB {dv:>+9.2f}GB {gate:>13}"
        )
    print("=" * 88)

    if args.out:
        Path(args.out).write_text(json.dumps({"preset": args.preset, "router": args.router, "results": results}, indent=2))
        print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()

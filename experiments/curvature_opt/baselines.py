"""Strong, fair baseline optimizers for benchmarking curvature-dynamics optimizers.

Includes:
  - AdamW (PyTorch standard)
  - Muon (exact quintic NS5 + layout-aware scaling, matching repo's muon.py)
  - NorMuon (2025/2026 SOTA: Muon + post-orthogonalization neuron-wise second-moment normalization)
  - ExactShampoo (oracle eigh-based two-sided Shampoo reference for upper-bound comparison)
"""

from __future__ import annotations

import torch
from math_ops import polar_ns5


def layout_scale(shape) -> float:
    """Standard Muon scaling max(1, fan_out / fan_in) ** 0.5 for 2D (out, in) weights."""
    fan_out, fan_in = shape[-2], shape[-1]
    return max(1.0, fan_out / fan_in) ** 0.5


class MuonOpt(torch.optim.Optimizer):
    """Muon for >=2D matrices, with automatic AdamW fallback for 1D/embedding params if marked."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        nesterov: bool = True,
        adam_lr: float | None = None,
        adam_betas=(0.9, 0.95),
        adam_eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            nesterov=nesterov,
            adam_lr=lr * 0.15 if adam_lr is None else adam_lr,
            adam_betas=adam_betas,
            adam_eps=adam_eps,
            use_matrix=True,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            mom = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            nesterov = group["nesterov"]
            adam_lr = group["adam_lr"]
            b1, b2 = group["adam_betas"]
            eps = group["adam_eps"]
            use_matrix = group["use_matrix"]

            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                st = self.state[p]
                if use_matrix and p.ndim >= 2:
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(mom).add_(g)
                    m_in = g.add(buf, alpha=mom) if nesterov else buf
                    upd = polar_ns5(m_in, steps=ns_steps)
                    scale = layout_scale(p.shape)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd.to(p.dtype), alpha=-lr * scale)
                else:
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                    st["step"] += 1
                    st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                    st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m_hat = st["m"] / (1.0 - b1 ** st["step"])
                    v_hat = st["v"] / (1.0 - b2 ** st["step"])
                    if wd != 0.0:
                        p.mul_(1.0 - adam_lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-adam_lr)
        return loss


class NorMuonOpt(torch.optim.Optimizer):
    """NorMuon (2025/2026): Muon orthogonalization + neuron-wise second-moment normalization."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        beta2: float = 0.95,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        eps: float = 1e-8,
        adam_lr: float | None = None,
        adam_betas=(0.9, 0.95),
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta2=beta2,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            eps=eps,
            adam_lr=lr * 0.15 if adam_lr is None else adam_lr,
            adam_betas=adam_betas,
            use_matrix=True,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            mom = group["momentum"]
            b2_norm = group["beta2"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            eps = group["eps"]
            adam_lr = group["adam_lr"]
            b1, b2 = group["adam_betas"]
            use_matrix = group["use_matrix"]

            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                st = self.state[p]
                if use_matrix and p.ndim >= 2:
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                        st["v_row"] = torch.zeros(g.shape[:-1] + (1,), device=g.device, dtype=torch.float32)
                        st["step"] = 0
                    st["step"] += 1
                    buf = st["buf"]
                    buf.mul_(mom).add_(g)
                    m_in = g.add(buf, alpha=mom)
                    O = polar_ns5(m_in, steps=ns_steps).float()
                    # Neuron-wise (row-wise) RMS normalization preserving Frobenius norm of O
                    row_energy = (O * O).mean(dim=-1, keepdim=True)
                    st["v_row"].mul_(b2_norm).add_(row_energy, alpha=1.0 - b2_norm)
                    v_hat = st["v_row"] / (1.0 - b2_norm ** st["step"])
                    O_norm = O / (v_hat.sqrt() + eps)
                    # Preserve Muon's global Frobenius norm so LR scale matches Muon
                    o_frob = O.norm().clamp(min=eps)
                    on_frob = O_norm.norm().clamp(min=eps)
                    upd = O_norm * (o_frob / on_frob)
                    scale = layout_scale(p.shape)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd.to(p.dtype), alpha=-lr * scale)
                else:
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                    st["step"] += 1
                    st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                    st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m_hat = st["m"] / (1.0 - b1 ** st["step"])
                    v_hat = st["v"] / (1.0 - b2 ** st["step"])
                    if wd != 0.0:
                        p.mul_(1.0 - adam_lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-adam_lr)
        return loss


class ExactShampooOpt(torch.optim.Optimizer):
    """Reference two-sided Shampoo with exact eigendecomposition (expensive oracle baseline)."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-6,
        update_freq: int = 5,
        weight_decay: float = 0.0,
        graft_rms: bool = True,
        adam_lr: float | None = None,
    ):
        defaults = dict(
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            update_freq=update_freq,
            weight_decay=weight_decay,
            graft_rms=graft_rms,
            adam_lr=lr * 0.15 if adam_lr is None else adam_lr,
            use_matrix=True,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _inv_fourth(A: torch.Tensor, eps: float) -> torch.Tensor:
        A32 = 0.5 * (A.float() + A.float().mT)
        evals, evecs = torch.linalg.eigh(A32)
        evals = evals.clamp(min=0.0)
        inv4 = (evals + eps).pow(-0.25)
        return (evecs * inv4.unsqueeze(0)) @ evecs.mT

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            b1 = group["beta1"]
            b2 = group["beta2"]
            eps = group["eps"]
            freq = group["update_freq"]
            wd = group["weight_decay"]
            graft = group["graft_rms"]
            adam_lr = group["adam_lr"]
            use_matrix = group["use_matrix"]

            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                st = self.state[p]
                if use_matrix and p.ndim == 2:
                    m, n = g.shape
                    if "step" not in st:
                        st["step"] = 0
                        st["M"] = torch.zeros_like(g, dtype=torch.float32)
                        st["L"] = torch.zeros((m, m), device=g.device, dtype=torch.float32)
                        st["R"] = torch.zeros((n, n), device=g.device, dtype=torch.float32)
                        st["L_inv4"] = torch.eye(m, device=g.device, dtype=torch.float32)
                        st["R_inv4"] = torch.eye(n, device=g.device, dtype=torch.float32)
                        if graft:
                            st["v_adam"] = torch.zeros_like(g, dtype=torch.float32)
                    st["step"] += 1
                    g32 = g.float()
                    st["M"].mul_(b1).add_(g32, alpha=1.0 - b1)
                    st["L"].mul_(b2).add_(g32 @ g32.mT, alpha=1.0 - b2)
                    st["R"].mul_(b2).add_(g32.mT @ g32, alpha=1.0 - b2)
                    if st["step"] == 1 or st["step"] % freq == 0:
                        bc2 = 1.0 - b2 ** st["step"]
                        L_hat = st["L"] / bc2
                        R_hat = st["R"] / bc2
                        eps_L = eps * (L_hat.diagonal().mean().clamp(min=1e-12))
                        eps_R = eps * (R_hat.diagonal().mean().clamp(min=1e-12))
                        st["L_inv4"] = self._inv_fourth(L_hat, float(eps_L))
                        st["R_inv4"] = self._inv_fourth(R_hat, float(eps_R))
                    m_hat = st["M"] / (1.0 - b1 ** st["step"])
                    upd = st["L_inv4"] @ m_hat @ st["R_inv4"]
                    if graft:
                        st["v_adam"].mul_(b2).addcmul_(g32, g32, value=1.0 - b2)
                        v_hat = st["v_adam"] / (1.0 - b2 ** st["step"])
                        adam_step = m_hat / (v_hat.sqrt() + 1e-8)
                        upd = upd * (adam_step.norm() / upd.norm().clamp(min=1e-12))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd.to(p.dtype), alpha=-lr)
                else:
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                    st["step"] += 1
                    st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                    st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m_hat = st["m"] / (1.0 - b1 ** st["step"])
                    v_hat = st["v"] / (1.0 - b2 ** st["step"])
                    if wd != 0.0:
                        p.mul_(1.0 - adam_lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(1e-8), value=-adam_lr)
        return loss

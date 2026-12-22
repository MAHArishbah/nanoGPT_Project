"""Production NanoGPT integration for GGNMuon (Scalable Pure-Matmul Kronecker GGN-Polar).

Drop-in replacement for `muon.build_muon_optimizer` that supports every feature of the
project's `model.py` (`GPT`) and `train.py` without modifying any file outside `experiments/`:

  - Exact parameter partitioning via `muon.partition_muon_params` (block >=2D matrices -> GGNMuon;
    wte/lm_head/wpe + MoE routers -> AdamW decay; 0D/1D norms/biases/v_lambda -> AdamW no-decay).
  - Fused projection splitting via `muon._muon_fused_spec`:
      * `CausalSelfAttention.c_attn` (3C, C): 3 splits along dim -2 (Q, K, V)
      * `SwiGLUMLP.c_fc` / shared expert `c_fc` (2H, C): 2 splits along dim -2 (gate, up)
      * `ExpertLinear.c_fc` (E, C, 2H): 2 splits along dim -1 (gate, up)
  - 3-D `ExpertLinear` (E, in, out) MoE routed experts:
      * Active-slot masked per-expert diagonal GGN pre-whitening (ignores zero-padded capacity slots)
      * Batched quintic Newton-Schulz Polar orthogonalization per fused chunk
      * Layout-aware update scaling matching `muon.muon_update_scale` (`fan_in=-2, fan_out=-1` for 3-D)
      * Output-neuron RMS balancing + JL-16 unbiased secant Edge-of-Stability (EoS) control
  - 2-D `nn.Linear` hidden block weights (attention, dense SwiGLU, shared experts):
      * Full Kronecker GGN via pure-matmul Newton-Schulz inverse fourth root on smaller dim
        min(m_out, n_in), diagonal GGN on wider dim (scalable=True, amortized every update_freq steps)
      * Pre-whitening STRICTLY inside Polar_NS5 (obeys the Spectral-Ceiling Law ||O_t||_2 = 1.0)
      * Post-polar neuron RMS balancing + JL-16 secant EoS control
  - Looped transformer (`loop='add'`) & gradient accumulation (`grad_accum_steps > 1`):
      * Forward & output-grad hooks accumulate unbiased running means across all micro-batches and
        BPTT loop passes within each optimizer step, then clear accumulators cleanly after `step()`.
  - `train.py` WSD/cosine scheduler & checkpoint compatibility via `muon.CombinedOptimizer`
    and `base_lr` param-group metadata.
"""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import ExpertLinear  # noqa: E402
from muon import (  # noqa: E402
    CombinedOptimizer,
    _muon_fused_spec,
    muon_update_scale,
    partition_muon_params,
)

from ggn_muon import spd_inv_fourth_root_ns, spd_inv_sqrt_ns  # noqa: E402
from spiked_ggn_polar import polar_newton_schulz5  # noqa: E402


class NanoGGNMuonMatrix(torch.optim.Optimizer):
    """Matrix-only GGNMuon optimizer for 2-D nn.Linear and 3-D ExpertLinear block weights."""

    def __init__(
        self,
        model: nn.Module,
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
        # Per-step accumulators: pid -> [sum_tensor, count_int]
        self._ggn_a_acc: dict[int, list] = {}
        self._ggn_b_acc: dict[int, list] = {}
        self._a_diag: dict[int, bool] = {}
        self._b_diag: dict[int, bool] = {}
        self._is_expert: dict[int, bool] = {}
        self._shared_jl: dict[tuple[int, int, str], torch.Tensor] = {}
        self._hooks: list = []
        self._register_hooks(model, scalable=scalable)

    def _register_hooks(self, model: nn.Module, scalable: bool):
        tracked_ids = {id(p) for g in self.param_groups for p in g["params"]}
        sub = self._sub

        for mod in model.modules():
            if isinstance(mod, nn.Linear) and id(mod.weight) in tracked_ids:
                pid = id(mod.weight)
                m_out, n_in = mod.weight.shape
                a_diag = scalable and (n_in > m_out)
                b_diag = scalable and (m_out > n_in)
                self._a_diag[pid] = a_diag
                self._b_diag[pid] = b_diag
                self._is_expert[pid] = False

                def fwd_hook_2d(m, inp, out, _pid=pid, _ad=a_diag, _bd=b_diag):
                    if not m.training or not torch.is_grad_enabled():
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
                # Weight shape: (E, in, out); use fast active-slot diagonal GGN per expert
                self._a_diag[pid] = True
                self._b_diag[pid] = True
                self._is_expert[pid] = True

                def fwd_hook_3d(m, inp, out, _pid=pid):
                    if not m.training or not torch.is_grad_enabled():
                        return
                    # x: (E, cap, in), zero-padded slots where row is all zeros
                    x = inp[0].detach().float()
                    active = (x.abs().sum(dim=-1, keepdim=True) > 0).float()  # (E, cap, 1)
                    denom = active.sum(dim=1).clamp(min=1.0)  # (E, 1)
                    cov_a = (x * x).sum(dim=1) / denom  # (E, in)
                    acc = self._ggn_a_acc.get(_pid)
                    if acc is None:
                        self._ggn_a_acc[_pid] = [cov_a, 1]
                    else:
                        acc[0].add_(cov_a)
                        acc[1] += 1

                    if out.requires_grad:
                        def _grad_hook_3d(go, __pid=_pid, _denom=denom):
                            g3 = go.detach().float()  # (E, cap, out)
                            cov_b = (g3 * g3).sum(dim=1) / _denom  # (E, out)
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
                        st["M"] = torch.zeros_like(g32)
                        if is_3d:
                            E, d_in, d_out = g32.shape
                            if has_a:
                                st["A_ema"] = torch.zeros((E, d_in), device=g.device)
                                st["A_inv"] = torch.ones((E, d_in), device=g.device)
                            if has_b:
                                st["B_ema"] = torch.zeros((E, d_out), device=g.device)
                                st["B_inv"] = torch.ones((E, d_out), device=g.device)
                            if layer_eos:
                                k = min(jl_rank, d_out)
                                st["S_jl"] = torch.zeros((E, d_in, k), device=g.device)
                                st["Y_jl"] = torch.zeros((E, d_in, k), device=g.device)
                                st["ema_curv"] = 0.0
                                st["ema_desc"] = 0.0
                            if row_norm:
                                # Output neurons are along dim=-1 for (E, in, out)
                                st["v_row"] = torch.zeros((E, 1, d_out), device=g.device)
                        else:
                            m_out, n_in = g32.shape
                            if has_a:
                                st["A_ema"] = (
                                    torch.zeros(n_in, device=g.device)
                                    if a_diag
                                    else torch.zeros((n_in, n_in), device=g.device)
                                )
                                st["A_inv"] = (
                                    torch.ones(n_in, device=g.device)
                                    if a_diag
                                    else torch.eye(n_in, device=g.device)
                                )
                            if has_b:
                                st["B_ema"] = (
                                    torch.zeros(m_out, device=g.device)
                                    if b_diag
                                    else torch.zeros((m_out, m_out), device=g.device)
                                )
                                st["B_inv"] = (
                                    torch.ones(m_out, device=g.device)
                                    if b_diag
                                    else torch.eye(m_out, device=g.device)
                                )
                            if layer_eos:
                                k = min(jl_rank, n_in)
                                st["S_jl"] = torch.zeros((m_out, k), device=g.device)
                                st["Y_jl"] = torch.zeros((m_out, k), device=g.device)
                                st["ema_curv"] = 0.0
                                st["ema_desc"] = 0.0
                            if row_norm:
                                st["v_row"] = torch.zeros((m_out, 1), device=g.device)

                    st["step"] += 1
                    t = st["step"]
                    layer_mult = 1.0

                    # 1. Cross-layer unbiased JL-16 secant EoS ratio
                    if layer_eos and t > 1:
                        last_dim = g32.shape[-1]
                        k = min(jl_rank, last_dim)
                        R = self._get_jl_matrix(last_dim, k, g.device)
                        M_prev_hat = st["M"] / (1.0 - b1 ** (t - 1))
                        Y = g32 - M_prev_hat
                        st["Y_jl"].mul_(0.75).add_(Y @ R, alpha=0.25)
                        if t > 2:
                            Y_jl_hat = st["Y_jl"] / (1.0 - 0.75 ** (t - 1))
                            S_jl = st["S_jl"]
                            curv_pen = float((Y_jl_hat * S_jl).sum())
                            desc = float((((-M_prev_hat) @ R) * S_jl).sum())
                            st["ema_curv"] = 0.9 * st["ema_curv"] + 0.1 * curv_pen
                            st["ema_desc"] = 0.9 * st["ema_desc"] + 0.1 * abs(desc)
                            if st["ema_desc"] > 1e-12:
                                psi = st["ema_curv"] / st["ema_desc"]
                                layer_mult = max(0.35, min(1.6, 1.35 / (1.0 + max(psi, -0.3))))

                    # 2. Nesterov momentum
                    st["M"].mul_(b1).add_(g32, alpha=1.0 - b1)
                    M_hat = st["M"] / (1.0 - b1 ** t)
                    M_in = (1.0 - b1) * g32 + b1 * M_hat if nesterov else M_hat

                    # 3. True GGN covariance EMA update (unbiased mean over micro-batches & loop passes)
                    if has_a and "A_ema" in st:
                        cov_a = acc_a[0] / acc_a[1]
                        st["A_ema"].mul_(bggn).add_(cov_a, alpha=1.0 - bggn)
                    if has_b and "B_ema" in st:
                        cov_b = acc_b[0] / acc_b[1]
                        st["B_ema"].mul_(bggn).add_(cov_b, alpha=1.0 - bggn)

                    # 4. Amortized inverse-fourth-root refresh (scale-normalized -> O(1) strictly in [0, 3.16])
                    if t == 1 or (t % freq == 0):
                        bc = 1.0 - bggn ** t
                        if "A_ema" in st:
                            A_hat = st["A_ema"] / bc
                            if is_3d:
                                mean_a = A_hat.mean(dim=-1, keepdim=True)
                                A_norm = torch.where(mean_a > 1e-30, A_hat / mean_a.clamp(min=1e-30), torch.ones_like(A_hat))
                                st["A_inv"] = (A_norm + reg).pow(-power)
                            elif a_diag:
                                mean_a = A_hat.mean()
                                A_norm = torch.where(mean_a > 1e-30, A_hat / mean_a.clamp(min=1e-30), torch.ones_like(A_hat))
                                st["A_inv"] = (A_norm + reg).pow(-power)
                            else:
                                n_in = g32.shape[-1]
                                eye_a = torch.eye(n_in, device=g.device)
                                mean_a = A_hat.diagonal().mean()
                                A_norm = torch.where(mean_a > 1e-30, A_hat / mean_a.clamp(min=1e-30), eye_a)
                                A_reg = A_norm + reg * eye_a
                                st["A_inv"] = (
                                    spd_inv_sqrt_ns(A_reg, steps=8)[0]
                                    if power >= 0.4
                                    else spd_inv_fourth_root_ns(A_reg, steps=8)
                                )
                        if "B_ema" in st:
                            B_hat = st["B_ema"] / bc
                            if is_3d:
                                mean_b = B_hat.mean(dim=-1, keepdim=True)
                                B_norm = torch.where(mean_b > 1e-30, B_hat / mean_b.clamp(min=1e-30), torch.ones_like(B_hat))
                                st["B_inv"] = (B_norm + reg).pow(-power)
                            elif b_diag:
                                mean_b = B_hat.mean()
                                B_norm = torch.where(mean_b > 1e-30, B_hat / mean_b.clamp(min=1e-30), torch.ones_like(B_hat))
                                st["B_inv"] = (B_norm + reg).pow(-power)
                            else:
                                m_out = g32.shape[-2]
                                eye_b = torch.eye(m_out, device=g.device)
                                mean_b = B_hat.diagonal().mean()
                                B_norm = torch.where(mean_b > 1e-30, B_hat / mean_b.clamp(min=1e-30), eye_b)
                                B_reg = B_norm + reg * eye_b
                                st["B_inv"] = (
                                    spd_inv_sqrt_ns(B_reg, steps=8)[0]
                                    if power >= 0.4
                                    else spd_inv_fourth_root_ns(B_reg, steps=8)
                                )

                    # 5. Pre-polar GGN whitening (strictly inside Polar -> Spectral-Ceiling Law)
                    M_pre = M_in
                    if is_3d:
                        # Weight shape (E, in, out): A_inv is (E, in), B_inv is (E, out)
                        if "A_inv" in st:
                            M_pre = M_pre * st["A_inv"].unsqueeze(-1)
                        if "B_inv" in st:
                            M_pre = M_pre * st["B_inv"].unsqueeze(-2)
                    else:
                        if "B_inv" in st:
                            M_pre = (
                                M_pre * st["B_inv"].unsqueeze(1)
                                if b_diag
                                else (st["B_inv"] @ M_pre)
                            )
                        if "A_inv" in st:
                            M_pre = (
                                M_pre * st["A_inv"].unsqueeze(0)
                                if a_diag
                                else (M_pre @ st["A_inv"])
                            )

                    # 6. Quintic NS5 Polar (respecting fused QKV / SwiGLU gate+up splits)
                    O = self._polar_with_fused_splits(M_pre, fused_splits, fused_dim, ns_steps)

                    # 7. Post-polar output-neuron RMS balancing (NorMuon-style)
                    if row_norm:
                        if is_3d:
                            # Output neurons on dim=-1 for (E, in, out)
                            row_energy = (O * O).mean(dim=-2, keepdim=True)  # (E, 1, out)
                            st["v_row"].mul_(0.95).add_(row_energy, alpha=0.05)
                            v_hat = st["v_row"] / (1.0 - 0.95 ** t)
                            un = O / (v_hat.sqrt() + 1e-8)
                            o_norm = O.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
                            u_norm = un.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
                            O = un * (o_norm / u_norm)
                        else:
                            row_energy = (O * O).mean(dim=-1, keepdim=True)  # (m_out, 1)
                            st["v_row"].mul_(0.95).add_(row_energy, alpha=0.05)
                            v_hat = st["v_row"] / (1.0 - 0.95 ** t)
                            un = O / (v_hat.sqrt() + 1e-8)
                            O = un * (O.norm().clamp(min=1e-12) / un.norm().clamp(min=1e-12))

                    # 8. Layout-aware step scaling (exact match with muon.py) + decoupled WD
                    sub_shape = list(p.shape)
                    if fused_splits > 1:
                        sub_shape[fused_dim] //= fused_splits
                    scale = muon_update_scale(p.ndim, sub_shape)
                    dW = -(lr * scale * layer_mult) * O

                    if layer_eos:
                        last_dim = g32.shape[-1]
                        k = min(jl_rank, last_dim)
                        R = self._get_jl_matrix(last_dim, k, g.device)
                        st["S_jl"].mul_(b1).add_(dW @ R)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(dW.to(p.dtype))
        finally:
            # Always clear per-step hook accumulators (no stale data or memory leaks)
            self._ggn_a_acc.clear()
            self._ggn_b_acc.clear()

        return loss


def build_ggn_muon_optimizer(
    model: nn.Module,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float],
    device_type: str,
    muon_lr: float = 0.015,
    muon_momentum: float = 0.85,
    muon_weight_decay: float = 0.01,
    muon_ns_steps: int = 5,
    router_weight_decay: bool = False,
    *,
    beta_ggn: float = 0.95,
    power: float = 0.25,
    reg: float = 1e-2,
    update_freq: int = 10,
    scalable: bool = True,
    subsample_tokens: int = 256,
    layer_eos: bool = True,
    row_norm: bool = True,
    jl_rank: int = 16,
    nesterov: bool = True,
) -> CombinedOptimizer:
    """Drop-in replacement for `muon.build_muon_optimizer` using GGNMuon + AdamW."""
    muon_params, adam_decay, adam_nodecay = partition_muon_params(
        model, router_weight_decay=router_weight_decay
    )
    muon_ids = {id(p) for p in muon_params}

    # Group matrix params by their fused split spec, exactly like muon.build_muon_optimizer
    by_spec: dict[tuple[int, int], list[torch.nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if p.requires_grad and id(p) in muon_ids:
            by_spec.setdefault(_muon_fused_spec(name, p, model), []).append(p)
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
    assert sum(len(g["params"]) for g in muon_groups) == len(muon_params)

    ggn_opt = NanoGGNMuonMatrix(
        model,
        muon_groups,
        lr=muon_lr,
        beta1=muon_momentum,
        beta_ggn=beta_ggn,
        power=power,
        reg=reg,
        update_freq=update_freq,
        scalable=scalable,
        subsample_tokens=subsample_tokens,
        layer_eos=layer_eos,
        row_norm=row_norm,
        jl_rank=jl_rank,
        ns_steps=muon_ns_steps,
        nesterov=nesterov,
        weight_decay=muon_weight_decay,
    )

    adam_groups = [
        {"params": adam_decay, "weight_decay": weight_decay, "base_lr": learning_rate},
        {"params": adam_nodecay, "weight_decay": 0.0, "base_lr": learning_rate},
    ]
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and device_type == "cuda"
    extra_args = dict(fused=True) if use_fused else dict()
    adam_opt = torch.optim.AdamW(adam_groups, lr=learning_rate, betas=betas, **extra_args)

    n_muon_params = sum(p.numel() for p in muon_params)
    n_adam_decay = sum(p.numel() for p in adam_decay)
    n_adam_nodecay = sum(p.numel() for p in adam_nodecay)
    print(f"num GGNMuon parameter tensors: {len(muon_params)}, with {n_muon_params:,} parameters")
    print(f"num AdamW decayed parameter tensors: {len(adam_decay)}, with {n_adam_decay:,} parameters")
    print(f"num AdamW non-decayed parameter tensors: {len(adam_nodecay)}, with {n_adam_nodecay:,} parameters")
    print(
        f"using GGNMuon (b1={muon_momentum}, p={power}, freq={update_freq}, eos={layer_eos}, "
        f"row_norm={row_norm}) + AdamW (fused AdamW: {use_fused})"
    )

    combined = CombinedOptimizer([ggn_opt, adam_opt])
    # Expose hook cleanup convenience on combined wrapper
    combined.remove_hooks = ggn_opt.remove_hooks
    return combined

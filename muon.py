"""
Muon optimizer (MomentUm Orthogonalized by Newton-Schulz) for 2-D and batched 3-D block weights,
paired with AdamW for embeddings, norms, scalars, biases and MoE routers.

Reference: Keller Jordan's Muon (https://kellerjordan.github.io/posts/muon/).
"""

import inspect
import torch


def newton_schulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz iteration to orthogonalise G (the nearest semi-orthogonal matrix).

    Supports both 2-D matrices (rows, cols) and batched 3-D tensors such as ExpertLinear weights
    (n_expert, in, out), orthogonalising each matrix slice independently. Runs in bfloat16 on
    CUDA (when supported) and float32 on CPU.
    """
    if G.ndim < 2:
        raise ValueError(f"newton_schulz5 expects a >=2D tensor, got shape {tuple(G.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    X = G.to(work_dtype)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    # normalise each matrix independently so every singular value starts in [0, 1]
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.mT if transposed else X


def muon_update_scale(param_ndim: int, submatrix_shape) -> float:
    """Layout-aware update scale max(1, fan_out / fan_in) ** 0.5 for a Muon (sub)matrix.

    - 2-D params (nn.Linear, layout (out, in)): fan_out = shape[-2], fan_in = shape[-1].
    - 3-D params (ExpertLinear, layout (E, in, out)): fan_out = shape[-1], fan_in = shape[-2].
    Decides by the original parameter's ndim (not chunks.ndim for fused splits).
    """
    if param_ndim == 3:
        fan_in, fan_out = submatrix_shape[-2], submatrix_shape[-1]
    else:
        fan_out, fan_in = submatrix_shape[-2], submatrix_shape[-1]
    return max(1.0, fan_out / fan_in) ** 0.5


class Muon(torch.optim.Optimizer):
    """Muon optimizer: Nesterov momentum followed by Newton-Schulz orthogonalisation.

    Handles 2-D Linear weights (out, in), 3-D ExpertLinear weights (n_expert, in, out), and fused
    projections (e.g. QKV c_attn, SwiGLU/MoE gate+up c_fc) via per-group (fused_splits, fused_dim),
    orthogonalising each sub-matrix independently. Each update is scaled by a layout-aware
    max(1, fan_out / fan_in) ** 0.5 (using (out, in) for 2-D nn.Linear params and (in, out) for
    3-D ExpertLinear params, measured on the sub-matrix when fused-split), with decoupled weight decay.
    """

    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.01, ns_steps=5, fused_splits=1, fused_dim=-2):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            fused_splits=fused_splits,
            fused_dim=fused_dim,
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
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            ns_steps = group["ns_steps"]
            fused_splits = group.get("fused_splits", 1)
            fused_dim = group.get("fused_dim", -2)
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if p.ndim < 2:
                    raise ValueError(f"Muon only supports >=2D parameters, got shape {tuple(p.shape)}")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                nesterov = g.add(buf, alpha=momentum)
                if fused_splits > 1:
                    if nesterov.size(fused_dim) % fused_splits != 0:
                        raise ValueError(
                            f"cannot split shape {tuple(nesterov.shape)} into {fused_splits} along dim {fused_dim}"
                        )
                    chunks = torch.stack(nesterov.chunk(fused_splits, dim=fused_dim), dim=0)
                    upd_chunks = newton_schulz5(chunks, steps=ns_steps)
                    upd = torch.cat(upd_chunks.unbind(0), dim=fused_dim)
                    scale = muon_update_scale(p.ndim, chunks.shape)
                else:
                    upd = newton_schulz5(nesterov, steps=ns_steps)
                    scale = muon_update_scale(p.ndim, p.shape)
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)
                p.add_(upd.to(p.dtype), alpha=-lr * scale)
        return loss


class CombinedOptimizer:
    """Thin wrapper over multiple PyTorch optimizers (e.g. Muon + AdamW) exposing one optimizer API.

    Every param_group stores its initial LR in 'base_lr' so a single LR schedule multiplier can
    scale AdamW's learning_rate and Muon's muon_lr in lockstep.
    """

    def __init__(self, optimizers):
        self.optimizers = list(optimizers)
        for opt in self.optimizers:
            for pg in opt.param_groups:
                pg.setdefault("base_lr", pg["lr"])

    @property
    def param_groups(self):
        return [pg for opt in self.optimizers for pg in opt.param_groups]

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict):
        states = state_dict["optimizers"]
        if len(states) != len(self.optimizers):
            raise ValueError(f"expected {len(self.optimizers)} optimizer states, got {len(states)}")
        for opt, sd in zip(self.optimizers, states):
            opt.load_state_dict(sd)


# def partition_muon_params(model):
def partition_muon_params(model, router_weight_decay=False):
    """Split model's trainable parameters into (muon_params, adam_decay_params, adam_nodecay_params).

    - Muon: every >=2-D weight matrix inside transformer blocks (attention c_attn/c_proj, dense MLP
      weights, routed ExpertLinear weights and shared expert weights), excluding the MoE router.
    - AdamW decay: >=2-D weights outside blocks (wte/lm_head, wpe), plus MoE routers when
      router_weight_decay is True (matching stack_exp.py).
    - AdamW no-decay: all 0-D/1-D params (norms, QK-norm gains, biases, v_lambda), plus MoE routers
      when router_weight_decay is False.
    """
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    muon_params = []
    adam_decay_params = []
    adam_nodecay_params = []
    for name, p in param_dict.items():
        if name.startswith("transformer.h.") and p.dim() >= 2 and "router" not in name:
            muon_params.append(p)
        # elif p.dim() >= 2 and "router" not in name:
        elif p.dim() >= 2 and (router_weight_decay or "router" not in name):
            adam_decay_params.append(p)
        else:
            adam_nodecay_params.append(p)

    # verify every trainable parameter landed in exactly one group
    grouped_ids = [id(p) for grp in (muon_params, adam_decay_params, adam_nodecay_params) for p in grp]
    assert len(grouped_ids) == len(set(grouped_ids)) == len(param_dict), (
        f"parameter partition mismatch: {len(grouped_ids)} grouped ({len(set(grouped_ids))} unique) "
        f"vs {len(param_dict)} trainable parameters"
    )
    return muon_params, adam_decay_params, adam_nodecay_params


def _muon_fused_spec(name: str, param: torch.Tensor, model) -> tuple[int, int]:
    """Return (fused_splits, fused_dim) so fused projections are orthogonalised as separate matrices.

    - attn.c_attn.weight (3*C, C): split into Q, K, V along dim -2.
    - SwiGLUMLP / MoE shared c_fc.weight (2*H, C): split into gate, up along dim -2.
    - MoEMLP ExpertLinear c_fc.weight (E, C, 2*H): split into gate, up along dim -1.
    - Everything else (c_proj, GELU c_fc): single matrix (1, -2).
    """
    if name.endswith(".attn.c_attn.weight"):
        return 3, -2
    if name.endswith(".mlp.c_fc.weight") and param.ndim == 3:
        return 2, -1
    if name.endswith(".mlp.shared.c_fc.weight"):
        return 2, -2
    if name.endswith(".mlp.c_fc.weight") and param.ndim == 2:
        cfg = getattr(model, "config", None)
        # if getattr(cfg, "mlp", None) == "swiglu":
        if getattr(cfg, "mlp", None) in ("swiglu", "moe"):
            return 2, -2
    return 1, -2


def build_muon_optimizer(
    model,
    weight_decay,
    learning_rate,
    betas,
    device_type,
    muon_lr=0.02,
    muon_momentum=0.95,
    muon_weight_decay=0.01,
    muon_ns_steps=5,
    router_weight_decay=False,
):
    """Build a CombinedOptimizer pairing Muon (block >=2-D matrices) with AdamW (everything else)."""
    # muon_params, adam_decay_params, adam_nodecay_params = partition_muon_params(model)
    muon_params, adam_decay_params, adam_nodecay_params = partition_muon_params(
        model, router_weight_decay=router_weight_decay
    )
    muon_ids = {id(p) for p in muon_params}
    # group Muon params by (fused_splits, fused_dim) so QKV and gate/up are orthogonalised separately
    by_spec: dict[tuple[int, int], list[torch.Tensor]] = {}
    for name, p in model.named_parameters():
        if p.requires_grad and id(p) in muon_ids:
            spec = _muon_fused_spec(name, p, model)
            by_spec.setdefault(spec, []).append(p)
    muon_groups = [
        {"params": params, "fused_splits": splits, "fused_dim": dim}
        for (splits, dim), params in by_spec.items()
    ]
    assert sum(len(g["params"]) for g in muon_groups) == len(muon_params)

    print(
        f"num Muon parameter tensors: {len(muon_params)}, "
        f"with {sum(p.numel() for p in muon_params):,} parameters"
    )
    print(
        f"num AdamW decayed parameter tensors: {len(adam_decay_params)}, "
        f"with {sum(p.numel() for p in adam_decay_params):,} parameters"
    )
    print(
        f"num AdamW non-decayed parameter tensors: {len(adam_nodecay_params)}, "
        f"with {sum(p.numel() for p in adam_nodecay_params):,} parameters"
    )
    muon_opt = Muon(
        muon_groups,
        lr=muon_lr,
        momentum=muon_momentum,
        weight_decay=muon_weight_decay,
        ns_steps=muon_ns_steps,
    )
    adam_groups = [
        {"params": adam_decay_params, "weight_decay": weight_decay},
        {"params": adam_nodecay_params, "weight_decay": 0.0},
    ]
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and device_type == "cuda"
    extra_args = dict(fused=True) if use_fused else dict()
    adamw_opt = torch.optim.AdamW(adam_groups, lr=learning_rate, betas=betas, **extra_args)
    print(f"using Muon + AdamW (fused AdamW: {use_fused})")
    return CombinedOptimizer([muon_opt, adamw_opt])

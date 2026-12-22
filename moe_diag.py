"""
MoE router health diagnostics shared by train.py (periodic eval table) and router_diag.py (checkpoint inspection).

Reads only router weights and expert_bias under torch.no_grad(); never mutates model state or RNG.
"""

from contextlib import nullcontext
import math

import torch
import torch.nn.functional as F


def block_role(cfg, block_idx: int) -> str:
    """Short 4-char role label for block_idx ('pre ', 'rec ', 'coda' when looped, else 'moe ')."""
    if getattr(cfg, "loop", "none") == "add":
        if block_idx < cfg.loop_prelude:
            return "pre "
        if block_idx < cfg.loop_prelude + cfg.loop_recur:
            return "rec "
        return "coda"
    return "moe "


@torch.no_grad()
def router_call_stats(x: torch.Tensor, mlp, gamma: float) -> dict[str, float]:
    """Compute fp32 router health metrics for one MoE call from its input x of shape (B, T, C)."""
    C = x.size(-1)
    E = mlp.n_expert
    z = x.reshape(-1, C).float() @ mlp.router.weight.float().t()  # raw logits (N, E)
    zc = z - z.mean(dim=-1, keepdim=True) if getattr(mlp, "router_center", False) else z
    if getattr(mlp, "moe_router", "softmax") == "sigmoid":
        s = torch.sigmoid(zc)
    else:
        s = torch.softmax(zc, dim=-1)
    if hasattr(mlp, "expert_bias"):
        b = mlp.expert_bias.float()
    else:
        b = torch.zeros(E, device=z.device, dtype=torch.float32)

    k_top = min(3, E)
    s_sorted = s.topk(k_top, dim=-1).values
    margin = s_sorted[:, 1] - s_sorted[:, 2] if k_top >= 3 else s_sorted[:, 0] - s_sorted[:, -1]
    sb = (s + b).topk(k_top, dim=-1).values
    bmargin = sb[:, 1] - sb[:, 2] if k_top >= 3 else sb[:, 0] - sb[:, -1]
    top_i = (s + b).topk(mlp.top_k, dim=-1).indices  # the real (biased) selection
    load = torch.bincount(top_i.flatten(), minlength=E).float()
    load_mean = load.mean().clamp_min(1e-9)

    # simulated drop at training capacity (same choice-major rule as MoEMLP.forward)
    N = z.size(0)
    k = mlp.top_k
    cap = min(N, math.ceil(mlp.capacity_factor * N * k / E))
    onehot = F.one_hot(top_i.t().reshape(-1), E)  # (k*N, E), choice-major
    pos = (onehot.cumsum(dim=0) * onehot).sum(dim=-1) - 1
    dropped = (pos >= cap).view(k, N)  # choice-major, like training

    return {
        "logit_mean": z.mean().item(),  # raw, BEFORE centring (shows drift)
        "logit_std": zc.std(dim=-1).mean().item(),  # per-token spread across experts
        "sat_pct": (100.0 * (zc.abs() > 3).float().mean()).item(),
        "mean_s": s.mean().item(),
        "top1_s": s_sorted[:, 0].mean().item(),
        "sens": (s * (1.0 - s)).mean().item(),
        "margin_med": margin.median().item(),
        "small_pct": (100.0 * (margin < 2.0 * gamma).float().mean()).item(),
        "bmargin_med": bmargin.median().item(),
        "bsmall_pct": (100.0 * (bmargin < 2.0 * gamma).float().mean()).item(),
        "load_max_mean": (load.max() / load_mean).item(),
        "load_min_mean": (load.min() / load_mean).item(),
        "capdrop_pct": (100.0 * dropped.float().mean()).item(),
        "capdrop_first": (100.0 * dropped[0].float().mean()).item(),
        "bias_spread": (b.max() - b.min()).item(),
        "bias_mean": b.mean().item(),
    }


@torch.no_grad()
def collect_router_stats(
    model,
    idx: torch.Tensor,
    loop_r: int | None = None,
    gamma: float = 0.01,
    ctx=None,
) -> list[tuple[int, int, dict[str, float]]]:
    """Run one no-grad forward on idx and return [(block_idx, pass_number, stats_dict), ...] in call order.

    Hooks attach to block.mlp (where args[0] is the ln_2 output) and are always removed in a finally block.
    """
    records: list[tuple[int, int, dict[str, float]]] = []
    pass_counts: dict[int, int] = {}
    handles = []

    def _make_hook(block_idx: int, mlp):
        def _pre_hook(_mod, args):
            p = pass_counts.get(block_idx, 0) + 1
            pass_counts[block_idx] = p
            records.append((block_idx, p, router_call_stats(args[0], mlp, gamma)))

        return _pre_hook

    try:
        for i, block in enumerate(model.transformer.h):
            if getattr(block, "is_moe", False):
                handles.append(block.mlp.register_forward_pre_hook(_make_hook(i, block.mlp)))
        ac = ctx if ctx is not None else nullcontext()
        with ac:
            if model.config.loop == "add":
                model(idx, loop_r=loop_r)
            else:
                model(idx)
    finally:
        for h in handles:
            h.remove()
    return records

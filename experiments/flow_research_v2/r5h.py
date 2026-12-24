"""Tier-1 harness for flow_research_v2: a 5L looped MoE that mirrors the CURRENT Run 5 recipe.

Differences from experiments/flow_ablation/l5_moe_ode.py (which used the OLD sigmoid aux-free recipe):
  * MoE = production model.py MoEMLP semantics: fp32 softmax router, top-2 with renormalised weights,
    capacity 1.25 x fair share during training (choice-major dropping, dropless eval), ExpertLinear
    (E, in, out) weights run as one bmm, dropout on the mixed routed output, 1 shared SwiGLU expert
    (h/2), routed experts h/4, dense block 0.
  * Switch load-balance loss E * sum f_e P_e (coef 0.01) + router z-loss (coef 0.001), averaged over
    every MoE call (loop calls included), exactly like GPT.forward(return_aux=True).
  * Muon = production muon.py: Nesterov momentum 0.85, lr 0.015, decoupled wd 0.01, fused QKV
    orthogonalised as 3 separate matrices, layout-aware scale on the sub-matrix, 3-D ExpertLinear.
  * AdamW (lr 1e-3, betas 0.9/0.95, wd 0.1, router in the decay group), WSD (warmup 8%, decay
    last 20% to 0), grad clip 1.0, EMA 0.98 and LAWA (5 snapshots x 10 steps) as in run6_ablation.
  * Loop: add (Run 5 production: h = recur(inj_norm(h + e))), r_train {1,2,3,4}, bptt 2, r_infer 2.

All candidate loop / objective variants live in LOOP_MODES / extra losses below so every arm runs the
identical data stream, init stream (base params are created first in the same order) and optimizer.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- data
def load_shakespeare(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = np.fromiter((stoi[ch] for ch in text), dtype=np.int64, count=len(text))
    n_val = max(4096, int(len(data) * 0.1))
    return data[:-n_val], data[-n_val:], len(chars)


def load_fineweb(dirpath: Path):
    tr = np.memmap(dirpath / "train.bin", dtype=np.uint16, mode="r")
    va = np.memmap(dirpath / "val.bin", dtype=np.uint16, mode="r")
    return tr, va, 50304


def sample_batch(tokens, batch_size, block_size, rng):
    max_start = len(tokens) - block_size - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([np.asarray(tokens[s:s + block_size], dtype=np.int64) for s in starts])
    y = np.stack([np.asarray(tokens[s + 1:s + 1 + block_size], dtype=np.int64) for s in starts])
    return torch.from_numpy(x), torch.from_numpy(y)


# ----------------------------------------------------------------------------- config
@dataclass
class Cfg:
    block_size: int = 128
    vocab_size: int = 65
    n_layer: int = 5
    n_head: int = 4
    n_embd: int = 192
    dropout: float = 0.05
    n_experts: int = 8
    top_k: int = 2
    capacity: float = 1.25
    aux_coef: float = 0.01
    z_coef: float = 0.001
    prelude: int = 1
    recur: int = 3
    coda: int = 1
    loop: str = "add"
    opts: dict = field(default_factory=dict)  # free-form candidate options


class RMSNorm(nn.Module):
    def __init__(self, ndim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(ndim))

    def forward(self, x):
        return F.rms_norm(x, (self.weight.shape[0],), self.weight, self.eps)


def build_rope_cache(seq_len, head_dim, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
    return freqs.cos()[None, None], freqs.sin()[None, None]


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


def sinusoidal_t(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half, 1))
    ang = t.float().unsqueeze(-1) * freqs * 2.0 * math.pi
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class TimeFiLM(nn.Module):
    def __init__(self, dim: int, hidden: int = 0):
        super().__init__()
        h = hidden if hidden > 0 else dim
        self.in_dim = h
        self.net = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2 * dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, t):
        scale, shift = self.net(sinusoidal_t(t, self.in_dim)).chunk(2, dim=-1)
        return x * (1.0 + scale) + shift


class Attn(nn.Module):
    def __init__(self, c: Cfg, layer_idx: int):
        super().__init__()
        self.c, self.layer_idx = c, layer_idx
        self.n_head, self.hd = c.n_head, c.n_embd // c.n_head
        self.c_attn = nn.Linear(c.n_embd, 3 * c.n_embd, bias=False)
        self.c_proj = nn.Linear(c.n_embd, c.n_embd, bias=False)
        self.resid_dropout = nn.Dropout(c.dropout)
        self.q_norm, self.k_norm = RMSNorm(self.hd), RMSNorm(self.hd)
        if layer_idx > 0:
            self.v_lambda = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, cos, sin, v1):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.hd).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.layer_idx == 0 or v1 is None:
            v1 = v
        else:
            v = self.v_lambda * v + (1.0 - self.v_lambda) * v1
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.c.dropout if self.training else 0.0,
                                           is_causal=not self.c.opts.get("bidir"))
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y)), v1


def dense_hidden(c: Cfg) -> int:
    return 64 * math.ceil(8 * c.n_embd / 3 / 64)  # production formula (512 at 192d)


class SwiGLU(nn.Module):
    """production SwiGLUMLP: fused gate/up c_fc (2H, C) + c_proj."""

    def __init__(self, d, hidden, dropout):
        super().__init__()
        self.c_fc = nn.Linear(d, 2 * hidden, bias=False)
        self.c_proj = nn.Linear(hidden, d, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        g, u = self.c_fc(x).chunk(2, dim=-1)
        return self.dropout(self.c_proj(F.silu(g) * u))


class ExpertLinear(nn.Module):
    def __init__(self, n_expert, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_expert, in_features, out_features))

    def forward(self, x):
        return torch.bmm(x, self.weight)


class MoE(nn.Module):
    """production MoEMLP (softmax + aux_loss branch), capacity dispatch, shared expert."""

    def __init__(self, c: Cfg):
        super().__init__()
        dense = dense_hidden(c)
        hidden = max(64, 64 * round(dense / (2 * c.top_k) / 64))          # 128
        shared_hidden = max(64, 64 * round(dense / 2 / 64))                # 256
        self.E, self.k, self.cap_f = c.n_experts, c.top_k, c.capacity
        self.router = nn.Linear(c.n_embd, c.n_experts, bias=False)
        self.c_fc = ExpertLinear(c.n_experts, c.n_embd, 2 * hidden)
        self.c_proj = ExpertLinear(c.n_experts, hidden, c.n_embd)
        self.dropout = nn.Dropout(c.dropout)
        self.shared = SwiGLU(c.n_embd, shared_hidden, c.dropout)
        self.record = None  # list -> diagnostics append (top_i, probs)

    def forward(self, x, logit_shift=None):
        B, T, C = x.size()
        N, E, k = B * T, self.E, self.k
        xf = x.reshape(N, C)
        logits = F.linear(xf.float(), self.router.weight.float())
        if logit_shift is not None:
            logits = logits + logit_shift
        probs = logits.softmax(dim=-1)
        top_w, top_i = probs.topk(k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        cap = min(N, math.ceil(self.cap_f * N * k / E)) if self.training else N
        onehot = F.one_hot(top_i.t().reshape(-1), E)
        pos = (onehot.cumsum(dim=0) * onehot).sum(dim=-1) - 1
        pos = pos.view(k, N).t()
        keep = pos < cap
        trash = E * cap
        own_trash = trash + torch.arange(N * k).view(N, k)
        slot = torch.where(keep, top_i * cap + pos, own_trash).reshape(-1)
        buf = xf.new_zeros(E * cap + N * k, C)
        buf = buf.index_copy(0, slot, xf.repeat_interleave(k, dim=0))
        h = self.c_fc(buf[:trash].view(E, cap, C))
        g, u = h.chunk(2, dim=-1)
        h = self.c_proj(F.silu(g) * u)
        out = torch.cat((h.reshape(E * cap, C), h.new_zeros(N * k, C)), dim=0)
        y = out[slot].view(N, k, C)
        y = (y * top_w.unsqueeze(-1).to(y.dtype)).sum(dim=1)
        y = self.dropout(y.view(B, T, C)) + self.shared(x)
        onehot_f = onehot.float()
        f = onehot_f.mean(dim=0)
        P = probs.mean(dim=0)
        lb = E * (f * P).sum()
        z = torch.logsumexp(logits, dim=-1).square().mean()
        drop = 1.0 - keep.float().mean()
        load = onehot_f.sum(dim=0).detach()
        ent = -(probs * probs.clamp_min(1e-9).log()).sum(-1).mean().detach()
        if self.record is not None:
            self.record.append((top_i.detach().clone(), probs.detach().clone()))
        return y, (lb, z, drop.detach(), load, ent)


class SSM(nn.Module):
    """Mamba-2-style selective state-space mixer (SSD form, scalar decay per head), causal by construction.
    x, z, B, C, dt = in_proj(x); x <- silu(causal depthwise conv4(x)); per head h:
        a_t = exp(-exp(A_log_h) * dt_t),  y_t = sum_{s<=t} (prod_{s<k<=t} a_k) (C_t . B_s) dt_s x_s + D_h x_t
    computed as a masked (T x T) decay matrix (T=128), then y * silu(z) -> RMSNorm -> c_proj."""

    def __init__(self, c: Cfg, d_state: int = 16):
        super().__init__()
        C, H = c.n_embd, c.n_head
        self.C, self.H, self.N, self.hd = C, H, d_state, C // H
        self.in_proj = nn.Linear(C, 2 * C + 2 * d_state + H, bias=False)
        self.conv = nn.Conv1d(C, C, 4, groups=C, padding=3, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, H)))
        dt0 = torch.exp(torch.linspace(math.log(1e-3), math.log(1e-1), H))
        self.dt_bias = nn.Parameter(dt0 + torch.log(-torch.expm1(-dt0)))  # inverse softplus
        self.D = nn.Parameter(torch.ones(H))
        self.norm = RMSNorm(C)
        self.c_proj = nn.Linear(C, C, bias=False)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        if getattr(self, "bidir", False):  # Hydra-lite: forward scan + scan of the time-reversed input, shared params
            return self._scan(x) + self._scan(x.flip(1)).flip(1)
        return self._scan(x)

    def _scan(self, x):
        B_, T, C = x.shape
        H, N, hd = self.H, self.N, self.hd
        xs, z, Bm, Cm, dt = self.in_proj(x).split([C, C, N, N, H], dim=-1)
        xs = F.silu(self.conv(xs.transpose(1, 2))[..., :T].transpose(1, 2))
        dt = F.softplus(dt + self.dt_bias)                      # (B,T,H)
        L = torch.cumsum(-torch.exp(self.A_log) * dt, dim=1)    # log decay prefix (B,T,H)
        seg = L[:, :, None, :] - L[:, None, :, :]               # (B,T,S,H) = sum_{s<k<=t} log a_k
        mask = torch.ones(T, T, dtype=torch.bool).tril()[None, :, :, None]
        decay = torch.exp(seg.masked_fill(~mask, float("-inf")))
        W = decay * torch.einsum("btn,bsn->bts", Cm, Bm)[..., None] * dt[:, None, :, :]
        xh = xs.view(B_, T, H, hd)
        y = torch.einsum("btsh,bshd->bthd", W, xh) + self.D[None, None, :, None] * xh
        y = self.norm(y.reshape(B_, T, C) * F.silu(z))
        return self.drop(self.c_proj(y))


def mixer_of(c: Cfg, layer_idx: int) -> str:
    """per-layer token mixer from opts mixers='a,a,s,a,a' (a=attention, s=SSM, p=parallel attention+SSM)."""
    m = c.opts.get("mixers")
    return "a" if not m else str(m).split(",")[layer_idx]


class Block(nn.Module):
    def __init__(self, c: Cfg, layer_idx: int):
        super().__init__()
        self.ln_1 = RMSNorm(c.n_embd)
        self.mixer = mixer_of(c, layer_idx)
        if self.mixer in ("a", "p"):
            self.attn = Attn(c, layer_idx)
        if self.mixer in ("s", "p"):
            self.ssm = SSM(c)
            self.ssm.bidir = bool(c.opts.get("bidir"))
        self.ln_2 = RMSNorm(c.n_embd)
        self.cond = None  # (B,T,cond_dim) timestep embedding set externally (mdlm.py) when opts adaln is on
        self.is_moe = layer_idx > 0
        self.mlp = MoE(c) if self.is_moe else SwiGLU(c.n_embd, dense_hidden(c), c.dropout)

    def _ada(self, i, xn):
        if self.cond is None or not hasattr(self, "ada"):
            return xn, 1.0
        sc, sh, g = self.ada[i](self.cond).chunk(3, dim=-1)
        return xn * (1 + sc) + sh, 1 + g

    def forward(self, x, cos, sin, v1, aux=None, logit_shift=None):
        xn, g1 = self._ada(0, self.ln_1(x))
        if self.mixer == "a":
            a, v1 = self.attn(xn, cos, sin, v1)
        elif self.mixer == "s":
            a = self.ssm(xn)
        else:  # parallel plumbing (Hymba-style): attention and SSM read the same input, outputs summed
            a, v1 = self.attn(xn, cos, sin, v1)
            a = a + self.ssm(xn)
        x = x + g1 * a
        xn2, g2 = self._ada(1, self.ln_2(x))
        if self.is_moe:
            m, st = self.mlp(xn2, logit_shift)
            if aux is not None:
                aux.append(st)
        else:
            m = self.mlp(xn2)
        return x + g2 * m, v1


# ----------------------------------------------------------------------------- model
class GPT(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        assert c.prelude + c.recur + c.coda == c.n_layer
        self.wte = nn.Embedding(c.vocab_size, c.n_embd)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([Block(c, i) for i in range(c.n_layer)])
        self.inj_norm = RMSNorm(c.n_embd)
        self.ln_f = RMSNorm(c.n_embd)
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight
        cos, sin = build_rope_cache(c.block_size, c.n_embd // c.n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        # ---- base init (identical RNG stream for every arm) ----
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c.n_layer))
        # ---- candidate-specific params are created AFTER base init so the base RNG stream matches ----
        self.extra = nn.ModuleDict()
        self.extra_p = nn.ParameterDict()
        LOOP_MODES[c.loop].build(self, c)
        if c.opts.get("dsm_lam"):
            # training-only latent denoising-score-matching head on the loop output (dropped at inference)
            self.extra["train_dsm"] = nn.Sequential(nn.Linear(c.n_embd, 2 * c.n_embd), nn.SiLU(),
                                                    nn.Linear(2 * c.n_embd, c.n_embd))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding, ExpertLinear)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def run_recur(self, h, cos, sin, v1, aux, logit_shift=None):
        for b in self.blocks[self.c.prelude:self.c.prelude + self.c.recur]:
            h, _ = b(h, cos, sin, v1, aux, logit_shift)
        return h

    def forward(self, idx, targets=None, r=2, bptt=None, trace=None, step_frac=None, states_only=False):
        B, T = idx.size()
        x = self.drop(self.wte(idx))
        cos, sin = self.rope_cos[:, :, :T], self.rope_sin[:, :, :T]
        v1 = None
        aux = []
        for b in self.blocks[:self.c.prelude]:
            x, v1 = b(x, cos, sin, v1, aux)
        e = x
        ctxinfo = dict(cos=cos, sin=sin, v1=v1, aux=aux, trace=trace, B=B, step_frac=step_frac)
        h, extra_loss = LOOP_MODES[self.c.loop].loop(self, e, r, bptt, ctxinfo)
        if self.training and "train_dsm" in self.extra:
            # DSM / Tweedie: h~ = h + sigma*eps, head predicts -eps from h~ (sigma * score); the gradient also
            # shapes h so that its local density is easy to denoise (smoother latent manifold)
            sig = float(self.c.opts.get("dsm_sigma", 0.3)) * h.pow(2).mean(-1, keepdim=True).sqrt().detach()
            eps = torch.randn_like(h)
            pred = self.extra["train_dsm"](F.rms_norm(h + sig * eps, (h.size(-1),)))
            dsm = (pred + eps).pow(2).mean()
            extra_loss = (0 if extra_loss is None else extra_loss) + float(self.c.opts["dsm_lam"]) * dsm
        for b in self.blocks[self.c.prelude + self.c.recur:]:
            h, v1 = b(h, cos, sin, v1, aux)
        hf = self.ln_f(h)
        if states_only:  # backbone use (bd.py): no lm_head
            return None, None, {"aux": aux, "extra_loss": extra_loss, "h_final": hf}
        logits = self.lm_head(hf)
        sc = self.c.opts.get("softcap")
        if sc and getattr(self, "softcap_on", True):  # tanh logit softcap (Gemma 2 / modded-nanogpt)
            logits = float(sc) * torch.tanh(logits / float(sc))
        out = {"aux": aux, "extra_loss": extra_loss, "h_final": hf}
        if targets is None:
            return logits, None, out
        ce = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        lb = torch.stack([a[0] for a in aux]).mean()
        z = torch.stack([a[1] for a in aux]).mean()
        out.update(lb=lb, z=z, drop=torch.stack([a[2] for a in aux]).mean(),
                   ent=torch.stack([a[4] for a in aux]).mean())
        total = ce + self.c.aux_coef * lb + self.c.z_coef * z
        if extra_loss is not None:
            total = total + extra_loss
        out["total"] = total
        return logits, ce, out


# ----------------------------------------------------------------------------- loop modes
class LoopMode:
    def build(self, m: GPT, c: Cfg):
        pass

    def loop(self, m: GPT, e, r, bptt, ci):
        raise NotImplementedError


def grad_ctx(i, r, bptt):
    return torch.no_grad() if (bptt is not None and i < r - bptt) else nullcontext()


def _trace(ci, i, h_prev, h_new, u=None, v=None):
    if ci["trace"] is not None:
        ci["trace"].append(dict(i=i, h_prev=h_prev.detach(), h=h_new.detach(),
                                u=None if u is None else u.detach(), v=None if v is None else v.detach()))


class AddLoop(LoopMode):
    """Run 5 production: h = recur(inj_norm(h + e))."""

    def loop(self, m, e, r, bptt, ci):
        h = e
        for i in range(r):
            with grad_ctx(i, r, bptt):
                hp = h
                h = m.inj_norm(h + e)
                h = m.run_recur(h, ci["cos"], ci["sin"], ci["v1"], ci["aux"])
                _trace(ci, i, hp, h)
        return h, None


class OdeLoop(LoopMode):
    """flow_ablation ODE_FLOW / ODE_PURE: h += softplus(s)/r * (recur(u) - u), u = [FiLM_t](inj_norm(h+e))."""

    def __init__(self, film: bool, film_hidden: int = 0):
        self.film, self.film_hidden = film, film_hidden

    def build(self, m, c):
        m.extra_p["ode_scale"] = nn.Parameter(torch.tensor(2.0))
        if self.film:
            m.extra["time_film"] = TimeFiLM(c.n_embd, c.opts.get("film_hidden", self.film_hidden))

    def loop(self, m, e, r, bptt, ci):
        h = e
        dt = 1.0 / r
        scale = F.softplus(m.extra_p["ode_scale"])
        for i in range(r):
            with grad_ctx(i, r, bptt):
                u = m.inj_norm(h + e)
                if self.film:
                    u = m.extra["time_film"](u, torch.full((1,), (i + 0.5) / r))
                out = m.run_recur(u, ci["cos"], ci["sin"], ci["v1"], ci["aux"])
                v = out - u
                hp = h
                h = h + (dt * scale) * v
                _trace(ci, i, hp, h, u, v)
        return h, None


LOOP_MODES: dict[str, LoopMode] = {
    "add": AddLoop(),
    "ode_flow": OdeLoop(film=True),
    "ode_pure": OdeLoop(film=False),
}


def register(name):
    def deco(cls):
        LOOP_MODES[name] = cls()
        return cls
    return deco


class RouterTime(nn.Module):
    """zero-init map from flow-time t to an E-dim router logit shift, one per recurrent MoE layer."""

    def __init__(self, n_layers, E, dim=16):
        super().__init__()
        self.dim = dim
        self.lin = nn.ModuleList([nn.Linear(dim, E, bias=True) for _ in range(n_layers)])
        for l in self.lin:
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)

    def forward(self, t):
        emb = sinusoidal_t(t, self.dim)
        return [l(emb) for l in self.lin]


def run_recur_shifted(m, h, ci, shifts):
    for j, b in enumerate(m.blocks[m.c.prelude:m.c.prelude + m.c.recur]):
        h, _ = b(h, ci["cos"], ci["sin"], ci["v1"], ci["aux"], None if shifts is None else shifts[j])
    return h


def time_of(i, r, c):
    """flow time for loop step i: 'mid' -> (i+0.5)/r (ODE); 'abs' -> (i+0.5)/4 (absolute loop index)."""
    mode = c.opts.get("tmode", "mid")
    if mode == "const":
        return 0.5  # control: same FiLM at every step (a learned static affine, no time dependence)
    return (i + 0.5) / r if mode == "mid" else (i + 0.5) / 4.0


@register("rt")
class RouterTimeAddLoop(LoopMode):
    """Run 5 add loop + router-only time conditioning (no residual-stream distortion)."""

    def build(self, m, c):
        m.extra["router_time"] = RouterTime(c.recur, c.n_experts)

    def loop(self, m, e, r, bptt, ci):
        h = e
        for i in range(r):
            with grad_ctx(i, r, bptt):
                hp = h
                shifts = m.extra["router_time"](torch.full((1,), time_of(i, r, m.c)))
                h = run_recur_shifted(m, m.inj_norm(h + e), ci, shifts)
                _trace(ci, i, hp, h)
        return h, None


@register("km")
class KMLoop(LoopMode):
    """Krasnoselskii-Mann relaxed fixed-point iteration: h <- h + alpha_c * (F(h) - h), F = recur(inj_norm(h+e))."""

    def build(self, m, c):
        m.extra_p["km_logit"] = nn.Parameter(torch.full((c.n_embd,), float(c.opts.get("km_init", 2.0))))

    def loop(self, m, e, r, bptt, ci):
        h = e
        alpha = torch.sigmoid(m.extra_p["km_logit"])
        for i in range(r):
            with grad_ctx(i, r, bptt):
                hp = h
                Fh = m.run_recur(m.inj_norm(h + e), ci["cos"], ci["sin"], ci["v1"], ci["aux"])
                h = h + alpha * (Fh - h)
                _trace(ci, i, hp, h, None, Fh - hp)
        return h, None


@register("ode_pc")
class OdePerChannel(LoopMode):
    """ODE_PURE with per-channel step sizes dt_c = softplus(s_c)/r."""

    def build(self, m, c):
        m.extra_p["ode_scale_c"] = nn.Parameter(torch.full((c.n_embd,), 2.0))

    def loop(self, m, e, r, bptt, ci):
        h = e
        scale = F.softplus(m.extra_p["ode_scale_c"]) / r
        for i in range(r):
            with grad_ctx(i, r, bptt):
                u = m.inj_norm(h + e)
                v = m.run_recur(u, ci["cos"], ci["sin"], ci["v1"], ci["aux"]) - u
                hp = h
                h = h + scale * v
                _trace(ci, i, hp, h, u, v)
        return h, None


@register("ode_rt")
class OdeRouterTime(LoopMode):
    """ODE_PURE + router-only time conditioning (time enters the experts' routing, not the residual stream)."""

    def build(self, m, c):
        m.extra_p["ode_scale"] = nn.Parameter(torch.tensor(2.0))
        m.extra["router_time"] = RouterTime(c.recur, c.n_experts)

    def loop(self, m, e, r, bptt, ci):
        h = e
        scale = F.softplus(m.extra_p["ode_scale"]) / r
        for i in range(r):
            with grad_ctx(i, r, bptt):
                u = m.inj_norm(h + e)
                shifts = m.extra["router_time"](torch.full((1,), time_of(i, r, m.c)))
                v = run_recur_shifted(m, u, ci, shifts) - u
                hp = h
                h = h + scale * v
                _trace(ci, i, hp, h, u, v)
        return h, None


def _rms(x):
    return x.pow(2).mean(-1, keepdim=True).sqrt()


@register("sde")
class SdeLoop(LoopMode):
    """Euler-Maruyama SDE loop (train) / probability-flow drift (eval):
    dh = s*v(h,t) dt + g(t) * rms(h) dW,  g(t) = softplus(a + b*t) (learned, init small).
    Training samples the SDE; eval integrates the drift only (deterministic, causal).
    opts: sde_g0 (initial softplus pre-activation, default -3 -> g~0.05), sde_fixed (no learned g)."""

    def build(self, m, c):
        m.extra_p["ode_scale"] = nn.Parameter(torch.tensor(2.0))
        m.extra_p["sde_a"] = nn.Parameter(torch.tensor(float(c.opts.get("sde_g0", -3.0))))
        m.extra_p["sde_b"] = nn.Parameter(torch.tensor(0.0))

    def loop(self, m, e, r, bptt, ci):
        h = e
        dt = 1.0 / r
        scale = F.softplus(m.extra_p["ode_scale"])
        for i in range(r):
            with grad_ctx(i, r, bptt):
                u = m.inj_norm(h + e)
                v = m.run_recur(u, ci["cos"], ci["sin"], ci["v1"], ci["aux"]) - u
                hp = h
                h = h + (dt * scale) * v
                if m.training:
                    t = (i + 0.5) / r
                    g = F.softplus(m.extra_p["sde_a"] + m.extra_p["sde_b"] * t)
                    if m.c.opts.get("sde_fixed"):
                        g = g.detach()
                    h = h + g * math.sqrt(dt) * _rms(hp.detach() if i == 0 else hp).detach() * torch.randn_like(h)
                _trace(ci, i, hp, h, u, v)
        return h, None


@register("ode_fp")
class OdeFokkerPlanck(LoopMode):
    """ODE_PURE + RNODE-style Fokker-Planck / transport regularisation of the probability flow:
    kinetic energy  lam_k * E||v||^2 / rms(u)^2  (straight, minimal-transport paths, OT-like) and
    Jacobian Frobenius  lam_j * E||J_v eps||^2 (Hutchinson, finite-difference JVP) which controls the
    divergence term d log p / dt = -tr(J_v) of the continuity (zero-noise Fokker-Planck) equation.
    Regulariser applied on the last (gradient-carrying) loop step only; zero inference cost."""

    def build(self, m, c):
        m.extra_p["ode_scale"] = nn.Parameter(torch.tensor(2.0))

    def loop(self, m, e, r, bptt, ci):
        h = e
        scale = F.softplus(m.extra_p["ode_scale"]) / r
        lam_k = float(m.c.opts.get("lam_k", 0.01))
        lam_j = float(m.c.opts.get("lam_j", 0.01))
        reg = None
        for i in range(r):
            with grad_ctx(i, r, bptt):
                u = m.inj_norm(h + e)
                out = m.run_recur(u, ci["cos"], ci["sin"], ci["v1"], ci["aux"])
                v = out - u
                if m.training and i == r - 1:
                    ke = (v.pow(2).mean(-1) / u.pow(2).mean(-1).detach()).mean()
                    reg = lam_k * ke
                    if lam_j > 0:
                        delta = 1e-2
                        eps = torch.randn_like(u)
                        out2 = m.run_recur(u + delta * eps, ci["cos"], ci["sin"], ci["v1"], None)
                        jv = (out2 - out) / delta - eps  # J_v eps, v = F(u) - u
                        reg = reg + lam_j * jv.pow(2).mean()
                hp = h
                h = h + scale * v
                _trace(ci, i, hp, h, u, v)
        return h, reg


@register("add_film")
class AddFilmLoop(LoopMode):
    """Run 5 add loop + TimeFiLM on the injected state (time conditioning without the ODE residual)."""

    def build(self, m, c):
        m.extra["time_film"] = TimeFiLM(c.n_embd, c.opts.get("film_hidden", 0))

    def loop(self, m, e, r, bptt, ci):
        h = e
        for i in range(r):
            with grad_ctx(i, r, bptt):
                hp = h
                u = m.extra["time_film"](m.inj_norm(h + e), torch.full((1,), time_of(i, r, m.c)))
                h = m.run_recur(u, ci["cos"], ci["sin"], ci["v1"], ci["aux"])
                _trace(ci, i, hp, h)
        return h, None


@register("add_aff")
class AddAffineLoop(LoopMode):
    """Control for ADDFILM: add loop with a direct learned per-channel affine on the injected state,
    u = inj_norm(h + e) * (1 + s) + b  (s, b zero-init 1-D params, AdamW no-decay group).
    opts aff = 'both' (default) | 'shift' (b only) | 'scale' (s only)."""

    def build(self, m, c):
        kind = c.opts.get("aff", "both")
        if kind in ("both", "scale"):
            m.extra_p["aff_s"] = nn.Parameter(torch.zeros(c.n_embd))
        if kind in ("both", "shift"):
            m.extra_p["aff_b"] = nn.Parameter(torch.zeros(c.n_embd))

    def loop(self, m, e, r, bptt, ci):
        h = e
        for i in range(r):
            with grad_ctx(i, r, bptt):
                hp = h
                u = m.inj_norm(h + e)
                if "aff_s" in m.extra_p:
                    u = u * (1.0 + m.extra_p["aff_s"])
                if "aff_b" in m.extra_p:
                    u = u + m.extra_p["aff_b"]
                h = m.run_recur(u, ci["cos"], ci["sin"], ci["v1"], ci["aux"])
                _trace(ci, i, hp, h)
        return h, None


@register("add_taff")
class AddTimeAffineLoop(LoopMode):
    """Cheap time-dependent FiLM without a hidden layer: [s, b](t) = A·sin_feat(t) + [s0, b0] (zero-init),
    u = inj_norm(h + e) * (1 + s) + b. ~6.5k params; use with --opt aff_lr=30 (fast group)."""

    def build(self, m, c):
        m.extra["aff_t"] = nn.Linear(16, 2 * c.n_embd)
        nn.init.zeros_(m.extra["aff_t"].weight)
        nn.init.zeros_(m.extra["aff_t"].bias)

    def loop(self, m, e, r, bptt, ci):
        h = e
        for i in range(r):
            with grad_ctx(i, r, bptt):
                hp = h
                sb = m.extra["aff_t"](sinusoidal_t(torch.full((1,), time_of(i, r, m.c)), 16))
                s_, b_ = sb.chunk(2, dim=-1)
                h = m.run_recur(m.inj_norm(h + e) * (1.0 + s_) + b_, ci["cos"], ci["sin"], ci["v1"], ci["aux"])
                _trace(ci, i, hp, h)
        return h, None


@register("diff")
class DiffusionLoop(LoopMode):
    """Diffusion-style denoising loop: the recurrent core is a noise-level-conditioned denoiser. Loop step i
    sees noise level sigma_i = sigma_max * (1 - (i+1)/r) (annealed to 0 at the last step) added to its input
    during training, and a FiLM on sigma tells it how much to denoise; eval runs the noise-free schedule."""

    def build(self, m, c):
        m.extra["time_film"] = TimeFiLM(c.n_embd, c.opts.get("film_hidden", 0))

    def loop(self, m, e, r, bptt, ci):
        h = e
        smax = float(m.c.opts.get("sigma_max", 0.5))
        for i in range(r):
            with grad_ctx(i, r, bptt):
                hp = h
                u = m.inj_norm(h + e)
                sig = smax * (1.0 - (i + 1) / r)
                if m.training and sig > 0:
                    u = u + sig * torch.randn_like(u)  # inj_norm output has rms ~ gain, so sigma is relative
                u = m.extra["time_film"](u, torch.full((1,), sig / max(smax, 1e-6)))
                h = m.run_recur(u, ci["cos"], ci["sin"], ci["v1"], ci["aux"])
                _trace(ci, i, hp, h)
        return h, None


# ----------------------------------------------------------------------------- optimizer (production muon.py)
def newton_schulz5(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.mT if transposed else X


# Polar Express degree-5 coefficients (Amsel et al. 2025, l=1e-3, cushion 0.02), first 5 iterations,
# with the 1.01 safety factor applied as in polar_express.py (all but the final 10th polynomial)
_PE_RAW = [(8.28721201814563, -23.595886519098837, 17.300387312530933),
           (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
           (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
           (3.3184196573706015, -2.488488024314874, 0.51004894012372),
           (2.300652019954817, -1.6689039845747493, 0.4188073119525673)]
_PE = [(a / 1.01, b / 1.01 ** 3, c / 1.01 ** 5) for a, b, c in _PE_RAW]


def polar_express5(G, steps=5):
    X = G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)
    for a, b, c in _PE[:steps]:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.mT if transposed else X


def muon_update_scale(param_ndim, shape):
    if param_ndim == 3:
        fan_in, fan_out = shape[-2], shape[-1]
    else:
        fan_out, fan_in = shape[-2], shape[-1]
    return max(1.0, fan_out / fan_in) ** 0.5


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.015, momentum=0.85, weight_decay=0.01, ns_steps=5, fused_splits=1, fused_dim=-2):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps,
                                      fused_splits=fused_splits, fused_dim=fused_dim))

    # opt-in tricks, toggled by the training loop (all False = production Muon, bit-identical)
    polar = False      # Polar Express NS coefficients
    normuon = False    # NorMuon per-neuron 2nd-moment normalisation (beta2 0.95), Frobenius norm preserved
    cwd = False        # cautious weight decay: decay only where sign(update) == sign(param)

    @torch.no_grad()
    def step(self):
        ns = polar_express5 if self.polar else newton_schulz5
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = st["momentum_buffer"]
                buf.mul_(g["momentum"]).add_(p.grad)
                nest = p.grad.add(buf, alpha=g["momentum"])
                fs, fd = g["fused_splits"], g["fused_dim"]
                if fs > 1:
                    chunks = torch.stack(nest.chunk(fs, dim=fd), dim=0)
                    upd = torch.cat(ns(chunks, g["ns_steps"]).unbind(0), dim=fd)
                    scale = muon_update_scale(p.ndim, chunks.shape)
                else:
                    upd = ns(nest, g["ns_steps"])
                    scale = muon_update_scale(p.ndim, p.shape)
                if self.normuon:
                    # neurons = output units: rows of a 2D (out,in) weight; last dim of 3D expert (E,in,out)
                    red = -2 if p.ndim == 3 else -1
                    sq = upd.float().square().mean(dim=red, keepdim=True)
                    if "nm_v" not in st:
                        st["nm_v"] = torch.zeros_like(sq)
                    st["nm_v"].mul_(0.95).add_(sq, alpha=0.05)
                    nu = upd.float() / (st["nm_v"].sqrt() + 1e-8)
                    upd = nu * (upd.float().norm() / (nu.norm() + 1e-12))
                if g["weight_decay"] and self.cwd:
                    mask = (upd * p) > 0
                    p.sub_(p * mask, alpha=g["lr"] * g["weight_decay"])
                elif g["weight_decay"]:
                    p.mul_(1.0 - g["lr"] * g["weight_decay"])
                p.add_(upd.to(p.dtype), alpha=-g["lr"] * scale)


def fused_spec(name, p):
    if name.endswith(".attn.c_attn.weight"):
        return 3, -2
    if name.endswith(".mlp.c_fc.weight") and p.ndim == 3:
        return 2, -1
    if name.endswith("c_fc.weight") and p.ndim == 2 and name.startswith("blocks."):
        return 2, -2  # shared expert / dense SwiGLU fused gate+up
    return 1, -2


def build_optimizers(model, lr, muon_lr, muon_mom=0.85, muon_wd=0.01):
    by_spec, adam_dec, adam_nodec, fast = {}, [], [], []
    fast_mult = float(model.c.opts.get("aff_lr", 1.0)) if hasattr(model, "c") else 1.0
    for name, p in model.named_parameters():
        fast_names = [f for f in str(model.c.opts.get("fast_names", "")).split(";") if f] if hasattr(model, "c") else []
        if fast_mult != 1.0 and (name.startswith("extra_p.aff_") or name.startswith("extra.aff_")
                                 or any(f in name for f in fast_names)):
            fast.append(p)
        elif ".ada." in name:  # AdaLN timestep projections (mdlm.py), zero-init: AdamW, no decay
            adam_nodec.append(p)
        elif name.startswith("blocks.") and p.dim() >= 2 and "router" not in name and ".conv." not in name:
            by_spec.setdefault(fused_spec(name, p), []).append(p)
        elif p.dim() >= 2:
            adam_dec.append(p)  # wte/lm_head, routers (router_weight_decay=True), candidate matrices
        else:
            adam_nodec.append(p)
    muon = Muon([{"params": ps, "fused_splits": s, "fused_dim": d} for (s, d), ps in by_spec.items()],
                lr=muon_lr, momentum=muon_mom, weight_decay=muon_wd)
    groups = [{"params": adam_dec, "weight_decay": 0.1}, {"params": adam_nodec, "weight_decay": 0.0}]
    if fast:
        if model.c.opts.get("switch_step") is not None:
            # mid-run switch: fast group trains at the base lr until switch_step, then ramps to lr*fast_mult
            groups.append({"params": fast, "weight_decay": 0.0, "lr": lr, "base_lr": lr, "fast_target": fast_mult})
        else:
            groups.append({"params": fast, "weight_decay": 0.0, "lr": lr * fast_mult, "base_lr": lr * fast_mult})
    adam = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))
    return [muon, adam], [muon_lr, lr]


def lr_mult(step, steps, warmup, shape="linear"):
    if step <= warmup:
        return step / warmup
    decay_start = int(steps * 0.8)
    if step <= decay_start:
        return 1.0
    frac = max(0.0, (steps - step) / max(1, steps - decay_start))  # 1 -> 0 over the decay phase
    if shape == "sqrt":  # 1-sqrt cooldown (Hagele et al. 2024)
        return max(0.0, 1.0 - math.sqrt(1.0 - frac))
    return frac


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def eval_loss(model, val_batches, r):
    was = model.training
    model.eval()
    out = []
    for xb, yb in val_batches:
        logits, _, _ = model(xb, None, r=r)
        out.append(float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))))
    model.train(was)
    return sum(out) / len(out)


@torch.no_grad()
def sync_buffers(dst, src):
    for db, sb in zip(dst.buffers(), src.buffers()):
        db.copy_(sb)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def train_only_params(model):
    """params that exist only for training (heads named 'train_*' in extra)."""
    n = 0
    for k, mod in model.extra.items():
        if k.startswith("train_"):
            n += sum(p.numel() for p in mod.parameters())
    for k, p in model.extra_p.items():
        if k.startswith("train_"):
            n += p.numel()
    return n


def self_check(c: Cfg, verbose=True):
    torch.manual_seed(0)
    m = GPT(c)
    opts, _ = build_optimizers(m, 1e-3, 0.015)
    xb = torch.randint(0, c.vocab_size, (2, 32))
    yb = torch.randint(0, c.vocab_size, (2, 32))
    _, ce, out = m(xb, yb, r=4, bptt=2, step_frac=0.5)
    assert torch.isfinite(out["total"]), "non-finite loss"
    out["total"].backward()
    gn = [p.grad.norm() for p in m.parameters() if p.grad is not None]
    assert all(torch.isfinite(g) for g in gn), "non-finite grads"
    for o in opts:
        o.step()
    m.eval()
    with torch.no_grad():
        x2 = xb.clone()
        x2[:, 16:] = (x2[:, 16:] + 1) % c.vocab_size
        diffs = []
        for r in (1, 2, 4, 8):
            l1, _, _ = m(xb, None, r=r)
            l2, _, _ = m(x2, None, r=r)
            diffs.append((l1[:, :16] - l2[:, :16]).abs().max().item())
    d = max(diffs)
    assert d < 1e-5, f"CAUSALITY VIOLATION max_diff={d}"
    n_all, n_train_only = count_params(m), train_only_params(m)
    if verbose:
        print(f"SELF-CHECK PASS loop={c.loop} opts={c.opts} params={n_all:,} infer_params={n_all - n_train_only:,} "
              f"causal_max_diff={d:.2e}")
    return dict(params=n_all, infer_params=n_all - n_train_only, causal_max_diff=d)


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/shakespeare_input.txt"))
    ap.add_argument("--fineweb", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eval-interval", type=int, default=50)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--muon-lr", type=float, default=0.015)
    ap.add_argument("--muon-mom", type=float, default=0.85)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--loop", default="add")
    ap.add_argument("--opt", action="append", default=[], help="key=value candidate option (repeatable)")
    ap.add_argument("--r-train", default="1,2,3,4")
    ap.add_argument("--r-eval", default="1,2,4,8")
    ap.add_argument("--bptt", type=int, default=2)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--save-model", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)

    opts = {}
    for kv in a.opt:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        opts[k] = v

    if a.fineweb:
        train_tok, val_tok, vocab = load_fineweb(ROOT / "data/fineweb_small")
    else:
        train_tok, val_tok, vocab = load_shakespeare(Path(a.data))
    c = Cfg(block_size=a.block_size, vocab_size=vocab, loop=a.loop, opts=opts)
    chk = self_check(c)
    if a.check:
        return
    assert a.out, "--out required"

    r_train = [int(x) for x in a.r_train.split(",")]
    r_eval = [int(x) for x in a.r_eval.split(",")]
    torch.manual_seed(a.seed)
    train_rng = np.random.default_rng(a.seed)
    val_rng = np.random.default_rng(a.seed + 99991)
    loop_rng = np.random.default_rng(a.seed + 424242)
    model = GPT(c)
    torch.manual_seed(a.seed + 7)  # same dropout stream for every arm regardless of extra params
    n_params = count_params(model)
    val_batches = [sample_batch(val_tok, a.batch_size, a.block_size, val_rng) for _ in range(a.eval_batches)]
    optims, base_lrs = build_optimizers(model, a.lr, a.muon_lr, a.muon_mom)
    warmup = max(10, int(a.steps * 0.08))
    stable_step = int(a.steps * 0.8)
    ema_model, lawa_model = None, None
    lawa_snaps: deque = deque(maxlen=5)

    def avg_model(snaps):
        nonlocal lawa_model
        if lawa_model is None:
            lawa_model = copy.deepcopy(model)
        with torch.no_grad():
            for i, lp in enumerate(lawa_model.parameters()):
                lp.copy_(sum(s[i] for s in snaps) / len(snaps))
        sync_buffers(lawa_model, model)
        return lawa_model

    def eval_point(full):
        rs = r_eval if full else [2, 4]
        by_r = {rv: round(eval_loss(model, val_batches, rv), 5) for rv in rs}
        ema = lawa = None
        if ema_model is not None:
            sync_buffers(ema_model, model)
            ema = {str(rv): round(eval_loss(ema_model, val_batches, rv), 5) for rv in (2, 4)}
        if lawa_snaps:
            lm = avg_model(lawa_snaps)
            lawa = {str(rv): round(eval_loss(lm, val_batches, rv), 5) for rv in (2, 4)}
        return by_r, ema, lawa

    curve = []
    by_r0, _, _ = eval_point(False)
    curve.append({"step": 0, "val_by_r": {str(k): v for k, v in by_r0.items()}})
    t_train, diverged, last = 0.0, False, float("nan")
    win = {"load": [], "lb": [], "z": [], "drop": [], "ent": [], "ce": []}
    snap240 = final = None
    t_wall0 = time.monotonic()
    sw = c.opts.get("switch_step")
    sw = int(sw) if sw is not None else None
    sw_ramp = max(1, int(c.opts.get("switch_ramp", 1)))
    sw_trace = []
    extra_evals = {sw + 30, sw + 100} if sw is not None else set()
    extra_evals |= {int(x) for x in str(c.opts.get("evals_at", "")).split(";") if x.strip()}
    tr_lo = int(c.opts.get("trace_from", sw - 20 if sw is not None else -1))
    tr_hi = int(c.opts.get("trace_to", sw + 150 if sw is not None else -2))
    stop_at = int(c.opts.get("stop_at", 0)) or None  # end early without changing the LR schedule
    for step in range(1, a.steps + 1):
        if stop_at is not None and step > stop_at:
            break
        t0 = time.monotonic()
        mlt = lr_mult(step, a.steps, warmup, str(c.opts.get("cooldown", "linear")))
        on = step >= int(c.opts.get("tricks_from", 0))
        for opt in optims:
            if isinstance(opt, Muon):
                opt.polar = on and bool(c.opts.get("polar"))
                opt.normuon = on and bool(c.opts.get("normuon"))
                opt.cwd = on and bool(c.opts.get("cwd"))
        model.softcap_on = on
        for opt, blr in zip(optims, base_lrs):
            for pg in opt.param_groups:
                pg["lr"] = pg.get("base_lr", blr) * mlt
                if "fast_target" in pg and sw is not None and step >= sw:
                    f = min(1.0, (step - sw + 1) / sw_ramp)
                    pg["lr"] *= 1.0 + (pg["fast_target"] - 1.0) * f
        xb, yb = sample_batch(train_tok, a.batch_size, a.block_size, train_rng)
        for opt in optims:
            opt.zero_grad(set_to_none=True)
        r_step = int(loop_rng.choice(r_train))
        _, ce, out = model(xb, yb, r=r_step, bptt=a.bptt, step_frac=step / a.steps)
        if not torch.isfinite(out["total"]):
            diverged = True
            break
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optims:
            opt.step()
        if step == warmup:
            ema_model = copy.deepcopy(model)
        elif step > warmup:
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.mul_(0.98).add_(p, alpha=0.02)
        if step >= warmup and step % 10 == 0:
            lawa_snaps.append([p.detach().clone() for p in model.parameters()])
        t_train += time.monotonic() - t0
        last = float(ce.detach())
        in_sw = tr_lo <= step <= tr_hi
        if step > a.steps - 50 or in_sw:
            # production: load summed over every call of each unique MoE layer
            per = {}
            n_pre = 0  # aux order: prelude MoE (none: block0 dense), recur*r, coda
            ids = []
            for i in range(r_step):
                ids += list(range(c.prelude, c.prelude + c.recur))
            ids += list(range(c.prelude + c.recur, c.n_layer))
            for u, st in zip(ids, out["aux"]):
                per[u] = st[3] if u not in per else per[u] + st[3]
            ld = torch.stack([per[u] for u in sorted(per)])
            ld_v = float((ld.max(1).values / ld.mean(1)).mean())
            if in_sw:
                sw_trace.append({"step": step, "r": r_step, "ce": round(last, 5), "load": round(ld_v, 4),
                                 "lb": round(float(out["lb"]), 4), "drop": round(float(out["drop"]), 4),
                                 "ent": round(float(out["ent"]), 4)})
            if step > a.steps - 50:
                win["load"].append(ld_v)
                for k in ("lb", "z", "drop", "ent"):
                    win[k].append(float(out[k]))
                win["ce"].append(last)
        if step % a.eval_interval == 0 or step == stable_step or step == a.steps or step in extra_evals:
            full = step in (stable_step, a.steps)
            by_r, ema, lawa = eval_point(full)
            if not all(math.isfinite(v) for v in by_r.values()):
                diverged = True
                break
            ent = {"step": step, "val_by_r": {str(k): v for k, v in by_r.items()}, "ema": ema, "lawa": lawa,
                   "train_s": round(t_train, 1)}
            curve.append(ent)
            print(json.dumps(ent), flush=True)
            if step == stable_step:
                snap240 = ent
            if step == a.steps:
                final = ent
    res = {
        "ok": not diverged, "args": vars(a), "cfg": asdict(c), "check": chk,
        "n_params": n_params, "infer_params": n_params - train_only_params(model),
        "final_train_ce": round(last, 5), "step240": snap240, "final": final,
        "final_by_r": final["val_by_r"] if final else None,
        "train_s": round(t_train, 1), "wall_s": round(time.monotonic() - t_wall0, 1),
        "train_tok_per_s": round(a.steps * a.batch_size * a.block_size / max(t_train, 1e-3), 1),
        "moe_load": round(float(np.mean(win["load"])), 4) if win["load"] else None,
        "lb": round(float(np.mean(win["lb"])), 4) if win["lb"] else None,
        "z": round(float(np.mean(win["z"])), 4) if win["z"] else None,
        "drop": round(float(np.mean(win["drop"])), 4) if win["drop"] else None,
        "router_entropy": round(float(np.mean(win["ent"])), 4) if win["ent"] else None,
        "curve": curve,
    }
    if sw_trace:
        res["switch_trace"] = sw_trace
    for k, p in model.extra_p.items():
        if p.numel() == 1:
            res.setdefault("learned", {})[k] = round(float(p), 5)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    if a.save_model:
        torch.save({"cfg": asdict(c), "model": model.state_dict()}, a.save_model)
    print("RESULT", json.dumps({k: res[k] for k in ("ok", "n_params", "final_by_r", "moe_load", "drop",
                                                    "router_entropy", "train_tok_per_s")}))


if __name__ == "__main__":
    main()

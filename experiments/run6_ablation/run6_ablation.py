"""Combined-stack A/B on the Lab's Shakespeare nanoGPT (CPU), extended for Run 6 ablations.

Starts as an exact copy of experiments/stack_ablation/stack_exp.py and adds 5 opt-in switches
(all default OFF; with all off, behaviour is bit-identical to stack_exp.py):

  --n-layer N              number of unique transformer blocks (default 4)
  --gated-attn             head-wise sigmoid gate on SDPA output (Qiu et al. 2025)
  --muon-scale {jordan,rms} Muon step scaling: jordan (existing) or Moonlight rms (Liu et al. 2025)
  EMA & LAWA               eval-only weight averaging (always computed, never alters training/RNG)
  --loop {none,cat,add}    looped transformer (prelude / recur x r / coda, truncated BPTT)
  --check                  run self-check assertions without training and print PASS

Writes one JSON result to --out.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- data (identical to harness)
def load_shakespeare(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = np.fromiter((stoi[ch] for ch in text), dtype=np.int64, count=len(text))
    n_val = max(4096, int(len(data) * 0.1))
    return data[:-n_val], data[-n_val:], len(chars)


def sample_batch(tokens, batch_size, block_size, rng):
    max_start = len(tokens) - block_size - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([tokens[s:s + block_size] for s in starts])
    y = np.stack([tokens[s + 1:s + 1 + block_size] for s in starts])
    return torch.from_numpy(x), torch.from_numpy(y)


# ----------------------------------------------------------------------------- model
@dataclass
class Cfg:
    block_size: int = 128
    vocab_size: int = 96
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 192
    dropout: float = 0.05
    qk_norm: bool = False
    vres: bool = False
    relu2: bool = False
    moe: bool = False
    n_experts: int = 8
    top_k: int = 2
    gated_attn: bool = False
    loop: str = "none"
    prelude: int = 1
    recur: int = 2
    coda: int = 1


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


class Attn(nn.Module):
    def __init__(self, c: Cfg, layer_idx: int):
        super().__init__()
        self.c, self.layer_idx = c, layer_idx
        self.n_head, self.hd = c.n_head, c.n_embd // c.n_head
        self.c_attn = nn.Linear(c.n_embd, 3 * c.n_embd, bias=False)
        self.c_proj = nn.Linear(c.n_embd, c.n_embd, bias=False)
        self.resid_dropout = nn.Dropout(c.dropout)
        if c.qk_norm:
            self.q_norm, self.k_norm = RMSNorm(self.hd), RMSNorm(self.hd)
        if c.vres and layer_idx > 0:
            self.v_lambda = nn.Parameter(torch.tensor(0.5))
        if c.gated_attn:
            self.gate = nn.Linear(c.n_embd, c.n_head, bias=False)

    def forward(self, x, cos, sin, v1):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.hd).transpose(1, 2)
        if self.c.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.c.vres:
            if self.layer_idx == 0:
                v1 = v
            else:
                v = self.v_lambda * v + (1.0 - self.v_lambda) * v1
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.c.dropout if self.training else 0.0,
                                           is_causal=True)
        if self.c.gated_attn:
            g = torch.sigmoid(self.gate(x))            # (B, T, nh)
            y = y * g.transpose(1, 2).unsqueeze(-1)    # one scalar per head per token
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y)), v1


def dense_hidden(c: Cfg) -> int:
    h = int(2 * (4 * c.n_embd) / 3)
    return ((h + 63) // 64) * 64                       # 512 for n_embd=192 (harness formula)


class SwiGLU(nn.Module):
    def __init__(self, d, hidden, dropout):
        super().__init__()
        self.w_gate = nn.Linear(d, hidden, bias=False)
        self.w_up = nn.Linear(d, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class ReLU2MLP(nn.Module):
    """Iso-parameter with SwiGLU: 2 matrices with hidden 1.5x (3 * d * h_swiglu == 2 * d * 1.5 h)."""

    def __init__(self, d, hidden, dropout):
        super().__init__()
        self.w_up = nn.Linear(d, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.w_down(F.relu(self.w_up(x)).square()))


def make_ffn(c: Cfg, hidden: int):
    if c.relu2:
        return ReLU2MLP(c.n_embd, int(hidden * 1.5), c.dropout)
    return SwiGLU(c.n_embd, hidden, c.dropout)


class MoE(nn.Module):
    """1 shared expert (h = dense/2) + E routed experts (h = dense/4), top-k=2: active FFN width = dense width.
    Sigmoid router; DeepSeek-V3 aux-loss-free balancing via a non-gradient selection bias."""

    def __init__(self, c: Cfg):
        super().__init__()
        h = dense_hidden(c)
        self.E, self.k = c.n_experts, c.top_k
        self.shared = make_ffn(c, h // 2)
        self.experts = nn.ModuleList([make_ffn(c, h // 4) for _ in range(self.E)])
        self.router = nn.Linear(c.n_embd, self.E, bias=False)
        self.register_buffer("sel_bias", torch.zeros(self.E))
        self.last_load = None
        self.last_step_load = None

    def forward(self, x):
        B, T, C = x.shape
        xf = x.reshape(-1, C)
        scores = torch.sigmoid(self.router(xf).float())                 # (N, E)
        idx = torch.topk(scores + self.sel_bias, self.k, dim=-1).indices  # bias only affects selection
        w = scores.gather(1, idx)
        w = (w / (w.sum(-1, keepdim=True) + 1e-9)).to(x.dtype)
        out = self.shared(xf)
        load = torch.zeros(self.E)
        for e in range(self.E):
            hit = idx == e                                               # (N, k)
            rows = hit.any(-1).nonzero(as_tuple=True)[0]
            load[e] = rows.numel()
            if rows.numel():
                we = (w * hit).sum(-1)[rows].unsqueeze(-1)
                out = out.index_add(0, rows, we * self.experts[e](xf[rows]))
        if self.training:
            self.last_load = load if self.last_load is None else self.last_load + load
        return out.view(B, T, C)

    @torch.no_grad()
    def update_bias(self, gamma: float):
        if self.last_load is None:
            return
        self.sel_bias += gamma * torch.sign(self.last_load.mean() - self.last_load)
        self.last_step_load = self.last_load
        self.last_load = None


class Block(nn.Module):
    def __init__(self, c: Cfg, layer_idx: int):
        super().__init__()
        self.ln_1 = RMSNorm(c.n_embd)
        self.attn = Attn(c, layer_idx)
        self.ln_2 = RMSNorm(c.n_embd)
        self.mlp = MoE(c) if (c.moe and layer_idx > 0) else make_ffn(c, dense_hidden(c))

    def forward(self, x, cos, sin, v1):
        a, v1 = self.attn(self.ln_1(x), cos, sin, v1)
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x, v1


class GPT(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        if c.loop != "none":
            assert c.prelude + c.recur + c.coda == c.n_layer, (
                f"prelude({c.prelude}) + recur({c.recur}) + coda({c.coda}) != n_layer({c.n_layer})"
            )
        self.wte = nn.Embedding(c.vocab_size, c.n_embd)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([Block(c, i) for i in range(c.n_layer)])
        if c.loop == "cat":
            self.adapter = nn.Linear(2 * c.n_embd, c.n_embd, bias=False)
            self.inj_norm = RMSNorm(c.n_embd)
        elif c.loop == "add":
            self.inj_norm = RMSNorm(c.n_embd)
        self.ln_f = RMSNorm(c.n_embd)
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight
        cos, sin = build_rope_cache(c.block_size, c.n_embd // c.n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._debug_h_req_grad = None
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _inject(self, h, e):
        if self.c.loop == "cat":
            return self.inj_norm(self.adapter(torch.cat([h, e], -1)))
        return self.inj_norm(h + e)

    def forward(self, idx, targets=None, r=None, bptt=None):
        T = idx.size(1)
        x = self.drop(self.wte(idx))
        cos, sin = self.rope_cos[:, :, :T], self.rope_sin[:, :, :T]
        v1 = None
        if self.c.loop == "none":
            for b in self.blocks:
                x, v1 = b(x, cos, sin, v1)
        else:
            assert r is not None and r >= 1
            prelude = self.blocks[:self.c.prelude]
            recur = self.blocks[self.c.prelude:self.c.prelude + self.c.recur]
            coda = self.blocks[self.c.prelude + self.c.recur:]
            for b in prelude:
                x, v1 = b(x, cos, sin, v1)
            e = x
            h = e
            for i in range(r):
                if self._debug_h_req_grad is not None:
                    self._debug_h_req_grad.append(h.requires_grad)
                ctx = torch.no_grad() if (bptt is not None and i < r - bptt) else nullcontext()
                with ctx:
                    h = self._inject(h, e)
                    for b in recur:
                        h, _ = b(h, cos, sin, v1)
            for b in coda:
                h, v1 = b(h, cos, sin, v1)
            x = h
        logits = self.lm_head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


# ----------------------------------------------------------------------------- Muon
def newton_schulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if transposed else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, scale="jordan"):
        super().__init__(params, dict(lr=lr, momentum=momentum, scale=scale))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"].mul_(g["momentum"]).add_(p.grad)
                upd = newton_schulz5(p.grad.add(buf, alpha=g["momentum"]))   # nesterov
                if g["scale"] == "rms":
                    mult = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                else:
                    mult = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(upd.to(p.dtype), alpha=-g["lr"] * mult)


# ----------------------------------------------------------------------------- train
@torch.no_grad()
def eval_loss(model, val_batches, r=None):
    model.eval()
    out = []
    for xb, yb in val_batches:
        logits, _ = model(xb, None, r=r)
        out.append(float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1)).item()))
    model.train()
    return sum(out) / len(out)


@torch.no_grad()
def sync_buffers(dst, src):
    for db, sb in zip(dst.buffers(), src.buffers()):
        db.copy_(sb)


def build_optimizers(model, opt_name, lr, muon_lr, muon_scale="jordan"):
    if opt_name == "adamw":
        dec = [p for p in model.parameters() if p.dim() >= 2]
        nodec = [p for p in model.parameters() if p.dim() < 2]
        opts = [torch.optim.AdamW([{"params": dec, "weight_decay": 0.1}, {"params": nodec, "weight_decay": 0.0}],
                                  lr=lr, betas=(0.9, 0.95))]
        base_lrs = [lr]
    else:
        muon_p, adam_dec, adam_nodec = [], [], []
        for name, p in model.named_parameters():
            if name.startswith("blocks.") and p.dim() == 2 and ".router." not in name and ".gate." not in name:
                muon_p.append(p)
            elif p.dim() >= 2:
                adam_dec.append(p)                                   # tied wte/lm_head, routers, gates, adapter
            else:
                adam_nodec.append(p)                                 # norms, v_lambda
        opts = [Muon(muon_p, lr=muon_lr, scale=muon_scale),
                torch.optim.AdamW([{"params": adam_dec, "weight_decay": 0.1},
                                   {"params": adam_nodec, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))]
        base_lrs = [muon_lr, lr]
    return opts, base_lrs


def lr_mult(step, steps, sched, warmup):
    if step <= warmup:
        return step / warmup
    if sched == "wsd":
        decay_start = int(steps * 0.8)
        return 1.0 if step <= decay_start else max(0.0, (steps - step) / max(1, steps - decay_start))
    prog = (step - warmup) / max(1, steps - warmup)                     # harness: cosine to 0.1x
    return 0.1 + 0.5 * 0.9 * (1.0 + math.cos(math.pi * prog))


def run_self_check():
    # 1. All switches off: param count equals stack_exp.py D's (3,116,163)
    torch.manual_seed(1337)
    c_base = Cfg(block_size=128, vocab_size=96, qk_norm=True, vres=True, moe=True)
    # Wait: vocab_size from shakespeare_input.txt is 65! Verify with real data if present, else check vocab=65
    shk = Path("/mnt/e/AI_ML/Prac/NanoGpt/shakespeare_input.txt")
    if not shk.exists():
        shk = Path(__file__).resolve().parents[2] / "data" / "shakespeare_input.txt"
    _, _, vocab = load_shakespeare(shk)
    m_d = GPT(Cfg(block_size=128, vocab_size=vocab, qk_norm=True, vres=True, moe=True))
    n_d = sum(p.numel() for p in m_d.parameters())
    assert n_d == 3116163, f"expected 3116163 params for D, got {n_d}"

    # 2. Gated attention: gate shapes (n_head, n_embd) in every block; in AdamW decay, not Muon
    m_g = GPT(Cfg(block_size=128, vocab_size=vocab, qk_norm=True, vres=True, moe=True, gated_attn=True))
    gate_ids = set()
    for blk in m_g.blocks:
        assert hasattr(blk.attn, "gate"), "missing gate in Attn"
        assert blk.attn.gate.weight.shape == (m_g.c.n_head, m_g.c.n_embd)
        gate_ids.add(id(blk.attn.gate.weight))
    opts_g, _ = build_optimizers(m_g, "muon", 1e-3, 0.02)
    muon_ids = {id(p) for p in opts_g[0].param_groups[0]["params"]}
    adam_dec_ids = {id(p) for p in opts_g[1].param_groups[0]["params"]}
    adam_nodec_ids = {id(p) for p in opts_g[1].param_groups[1]["params"]}
    assert gate_ids.isdisjoint(muon_ids), "gate params must not be in Muon"
    assert gate_ids <= adam_dec_ids, "gate params must be in AdamW decay"
    assert gate_ids.isdisjoint(adam_nodec_ids), "gate params must not be in AdamW no-decay"

    # 3. RMS scaling: exact update check on a known 2-D grad
    torch.manual_seed(0)
    w = nn.Parameter(torch.randn(12, 32))
    w0 = w.detach().clone()
    g_known = torch.randn_like(w)
    w.grad = g_known.clone()
    opt_rms = Muon([w], lr=3e-3, momentum=0.95, scale="rms")
    opt_rms.step()
    # first step: buf = g_known, nesterov = g_known + 0.95 * g_known = 1.95 * g_known
    expected_upd = newton_schulz5(g_known * 1.95)
    expected_w = w0 - (3e-3 * 0.2 * math.sqrt(max(12, 32))) * expected_upd
    torch.testing.assert_close(w.detach(), expected_w, atol=1e-6, rtol=1e-6)

    # 4. Loop: r=4, bptt=2 -> prelude gets non-zero grads, h.requires_grad is False before loop 3, r=1 runs, v1 is block 0's v
    for loop_mode in ("cat", "add"):
        torch.manual_seed(1)
        m_l = GPT(Cfg(block_size=32, vocab_size=vocab, n_layer=4, n_head=4, n_embd=64,
                      dropout=0.0, qk_norm=True, vres=True, moe=True, loop=loop_mode,
                      prelude=1, recur=2, coda=1))
        # capture block 0's returned v1 and verify block 1 receives that exact v1 on every loop
        captured = {"v1_b0": None, "v1_b1": []}
        def hook_b0(mod, inp, out):
            captured["v1_b0"] = out[1]
        def hook_b1(mod, inp):
            captured["v1_b1"].append(inp[3])
        h0 = m_l.blocks[0].attn.register_forward_hook(hook_b0)
        h1 = m_l.blocks[1].attn.register_forward_pre_hook(hook_b1)
        m_l._debug_h_req_grad = []
        xb = torch.randint(0, vocab, (2, 16))
        yb = torch.randint(0, vocab, (2, 16))
        _, loss = m_l(xb, yb, r=4, bptt=2)
        loss.backward()
        h0.remove()
        h1.remove()
        # before loop 1 (idx 0): True; before loop 2 (idx 1): False; before loop 3 (idx 2): False; before loop 4 (idx 3): True
        assert m_l._debug_h_req_grad == [True, False, False, True], (
            f"unexpected h.requires_grad sequence for {loop_mode}: {m_l._debug_h_req_grad}"
        )
        assert captured["v1_b0"] is not None and len(captured["v1_b1"]) == 4
        assert all(v is captured["v1_b0"] for v in captured["v1_b1"]), "v1 must stay block 0's v across all loops"
        prelude_grad_norm = sum(p.grad.abs().sum().item() for p in m_l.blocks[0].parameters() if p.grad is not None)
        assert prelude_grad_norm > 0.0, f"prelude weights got zero grad in {loop_mode}"
        if loop_mode == "cat":
            opts_l, _ = build_optimizers(m_l, "muon", 1e-3, 0.02)
            assert id(m_l.adapter.weight) in {id(p) for p in opts_l[1].param_groups[0]["params"]}
        # r=1 runs cleanly
        m_l._debug_h_req_grad = None
        m_l.zero_grad()
        _, loss1 = m_l(xb, yb, r=1, bptt=2)
        loss1.backward()
        assert torch.isfinite(loss1)

    # 5. EMA / LAWA: after a few steps EMA differs from raw; LAWA equals uniform mean of stored copies
    torch.manual_seed(2)
    m_avg = GPT(Cfg(block_size=16, vocab_size=vocab, n_layer=2, n_head=2, n_embd=32, dropout=0.0))
    opts_a, _ = build_optimizers(m_avg, "adamw", 1e-2, 0.02)
    ema_m = copy.deepcopy(m_avg)
    snaps = deque(maxlen=5)
    for stp in range(1, 6):
        xb = torch.randint(0, vocab, (2, 16))
        yb = torch.randint(0, vocab, (2, 16))
        opts_a[0].zero_grad(set_to_none=True)
        _, l = m_avg(xb, yb)
        l.backward()
        opts_a[0].step()
        with torch.no_grad():
            for ep, p in zip(ema_m.parameters(), m_avg.parameters()):
                ep.mul_(0.98).add_(p, alpha=0.02)
        snaps.append([p.detach().cpu().clone() for p in m_avg.parameters()])
    diff = sum((ep - p).abs().sum().item() for ep, p in zip(ema_m.parameters(), m_avg.parameters()))
    assert diff > 0.0, "EMA should differ from raw after training steps"
    lawa_m = copy.deepcopy(m_avg)
    with torch.no_grad():
        for i, lp in enumerate(lawa_m.parameters()):
            lp.copy_(sum(s[i] for s in snaps) / len(snaps))
    for i, lp in enumerate(lawa_m.parameters()):
        expected = torch.stack([s[i] for s in snaps], dim=0).mean(dim=0)
        torch.testing.assert_close(lp, expected, atol=1e-6, rtol=1e-6)

    print("PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/e/AI_ML/Prac/NanoGpt/shakespeare_input.txt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eval-interval", type=int, default=50)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--opt", choices=("adamw", "muon"), default="adamw")
    ap.add_argument("--sched", choices=("cosine", "wsd"), default="cosine")
    ap.add_argument("--bias-gamma", type=float, default=0.01)
    for f in ("qk-norm", "vres", "relu2", "moe"):
        ap.add_argument(f"--{f}", action="store_true")
    # new opt-in switches (all default OFF / existing values)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--gated-attn", action="store_true")
    ap.add_argument("--muon-scale", choices=("jordan", "rms"), default="jordan")
    ap.add_argument("--loop", choices=("none", "cat", "add"), default="none")
    ap.add_argument("--prelude", type=int, default=1)
    ap.add_argument("--recur", type=int, default=2)
    ap.add_argument("--coda", type=int, default=1)
    ap.add_argument("--r-train", default="1,2,3,4")
    ap.add_argument("--r-eval", default="1,2,4,8")
    ap.add_argument("--bptt", type=int, default=2)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    if a.check:
        run_self_check()
        return
    if not a.out:
        ap.error("--out is required unless --check is passed")

    r_train = [int(x) for x in a.r_train.split(",")]
    r_eval = [int(x) for x in a.r_eval.split(",")]
    looped = a.loop != "none"

    train_tok, val_tok, vocab = load_shakespeare(Path(a.data))
    torch.manual_seed(a.seed)
    train_rng = np.random.default_rng(a.seed)
    val_rng = np.random.default_rng(a.seed + 99991)
    loop_rng = np.random.default_rng(a.seed + 424242) if looped else None
    c = Cfg(
        block_size=a.block_size, vocab_size=vocab, n_layer=a.n_layer,
        qk_norm=a.qk_norm, vres=a.vres, relu2=a.relu2, moe=a.moe,
        gated_attn=a.gated_attn, loop=a.loop, prelude=a.prelude, recur=a.recur, coda=a.coda,
    )
    model = GPT(c)
    n_params = sum(p.numel() for p in model.parameters())
    val_batches = [sample_batch(val_tok, a.batch_size, a.block_size, val_rng) for _ in range(a.eval_batches)]

    opts, base_lrs = build_optimizers(model, a.opt, a.lr, a.muon_lr, muon_scale=a.muon_scale)
    moes = [m for m in model.modules() if isinstance(m, MoE)]

    warmup = max(10, int(a.steps * 0.08))
    stable_step = int(a.steps * 0.8)

    ema_model = None
    lawa_model = None
    lawa_snaps: deque[list[torch.Tensor]] = deque(maxlen=5)

    def eval_point():
        if looped:
            by_r = {rv: round(eval_loss(model, val_batches, r=rv), 5) for rv in r_eval}
            raw_vl = by_r[4]
        else:
            by_r = None
            raw_vl = round(eval_loss(model, val_batches), 5)
        eval_r = 4 if looped else None
        ema_vl = None
        if ema_model is not None:
            sync_buffers(ema_model, model)
            ema_vl = round(eval_loss(ema_model, val_batches, r=eval_r), 5)
        lawa_vl = None
        if lawa_snaps:
            nonlocal lawa_model
            if lawa_model is None:
                lawa_model = copy.deepcopy(model)
            with torch.no_grad():
                for i, lp in enumerate(lawa_model.parameters()):
                    lp.copy_(sum(s[i] for s in lawa_snaps) / len(lawa_snaps))
            sync_buffers(lawa_model, model)
            lawa_vl = round(eval_loss(lawa_model, val_batches, r=eval_r), 5)
        return raw_vl, ema_vl, lawa_vl, by_r

    raw0, ema0, lawa0, by_r0 = eval_point()
    entry0 = {"step": 0, "val_loss": raw0, "ema_val_loss": ema0, "lawa_val_loss": lawa0}
    if by_r0 is not None:
        entry0["val_by_r"] = {str(k): v for k, v in by_r0.items()}
    curve = [entry0]

    t0, diverged, last = time.monotonic(), False, float("nan")
    loads = []
    val_240 = None
    final_triplet = None
    final_by_r = None

    for step in range(1, a.steps + 1):
        m = lr_mult(step, a.steps, a.sched, warmup)
        for opt, blr in zip(opts, base_lrs, strict=True):
            for pg in opt.param_groups:
                pg["lr"] = blr * m
        xb, yb = sample_batch(train_tok, a.batch_size, a.block_size, train_rng)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        if looped:
            r_step = int(loop_rng.choice(r_train))
            _, loss = model(xb, yb, r=r_step, bptt=a.bptt)
        else:
            _, loss = model(xb, yb)
        if not torch.isfinite(loss):
            diverged = True
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in opts:
            opt.step()
        for mo in moes:
            mo.update_bias(a.bias_gamma)

        # EMA & LAWA updates (eval-only, never affect training or RNG)
        if step == warmup:
            ema_model = copy.deepcopy(model)
        elif step > warmup:
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.mul_(0.98).add_(p, alpha=0.02)
        if step >= warmup and step % 10 == 0:
            lawa_snaps.append([p.detach().cpu().clone() for p in model.parameters()])

        last = float(loss.item())
        if moes and step > a.steps - 50:
            ld = torch.stack([mo.last_step_load for mo in moes])
            loads.append(float((ld.max(1).values / ld.mean(1)).mean()))

        if step % a.eval_interval == 0 or step == stable_step or step == a.steps:
            vl, ema_vl, lawa_vl, by_r = eval_point()
            if not math.isfinite(vl):
                diverged = True
                break
            entry = {
                "step": step,
                "val_loss": vl,
                "ema_val_loss": ema_vl,
                "lawa_val_loss": lawa_vl,
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
            if by_r is not None:
                entry["val_by_r"] = {str(k): v for k, v in by_r.items()}
            curve.append(entry)
            if step == stable_step:
                val_240 = {"raw": vl, "ema": ema_vl, "lawa": lawa_vl}
            if step == a.steps:
                final_triplet = {"raw": vl, "ema": ema_vl, "lawa": lawa_vl}
                if by_r is not None:
                    final_by_r = {str(k): v for k, v in by_r.items()}

    wall = time.monotonic() - t0
    eff_depth = float(a.prelude + a.recur * (sum(r_train) / len(r_train)) + a.coda) if looped else float(a.n_layer)
    res = {
        "ok": not diverged,
        "args": vars(a),
        "n_params": n_params,
        "eff_depth": eff_depth,
        "final_val_loss": curve[-1]["val_loss"],
        "final_train_loss": round(last, 5),
        "val_240": val_240,
        "final": final_triplet,
        "wall_s": round(wall, 2),
        "tokens_per_sec": round(curve[-1]["step"] * a.batch_size * a.block_size / max(wall, 1e-3), 1),
        "moe_max_over_mean_load": round(sum(loads) / len(loads), 3) if loads else None,
        "curve": curve,
    }
    if final_by_r is not None:
        res["final_by_r"] = final_by_r
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({
        k: res[k] for k in ("ok", "n_params", "eff_depth", "final_val_loss", "final", "wall_s",
                            "tokens_per_sec", "moe_max_over_mean_load")
    }))


if __name__ == "__main__":
    main()

"""Combined-stack A/B on the Lab's Shakespeare nanoGPT (CPU), outside the Lab sandbox.

Replicates ml_researcher/lab_targets/nanogpt_shakespeare/train.py exactly (data split, batch sampling RNGs,
fixed val batches, AdamW + warmup/cosine, grad clip, eval from logits) so arm A reproduces the Lab baseline,
then adds switches the Lab cannot test (optimizer, LR schedule):

  --qk-norm        RMSNorm on q and k per head (learnable gain), before RoPE        [arXiv 2010.04245]
  --vres           value residual: v_l = lam_l * v_l + (1 - lam_l) * v_1, lam init 0.5 [arXiv 2410.17897]
  --relu2          iso-param ReLU^2 MLP (2 matrices, hidden 1.5x SwiGLU hidden)
  --moe            layer 0 dense, layers 1.. MoE: 1 shared expert (h=256) + 8 routed (h=128), top-2,
                   sigmoid router, DeepSeek-V3 aux-loss-free bias balancing (active FFN width = dense)
  --opt muon       Muon (Newton-Schulz 5, momentum 0.95 nesterov) on hidden 2-D matrices in blocks;
                   AdamW (harness settings) on embeddings/lm_head (tied), norms, scalars, router
  --sched wsd      warmup (same 8%) -> constant -> linear decay to 0 over the last 20% of steps
Writes one JSON result to --out.
"""
from __future__ import annotations

import argparse
import json
import math
import time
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
            self.last_load = load
        return out.view(B, T, C)

    @torch.no_grad()
    def update_bias(self, gamma: float):
        if self.last_load is None:
            return
        self.sel_bias += gamma * torch.sign(self.last_load.mean() - self.last_load)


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
        self.wte = nn.Embedding(c.vocab_size, c.n_embd)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([Block(c, i) for i in range(c.n_layer)])
        self.ln_f = RMSNorm(c.n_embd)
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight
        cos, sin = build_rope_cache(c.block_size, c.n_embd // c.n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.drop(self.wte(idx))
        cos, sin = self.rope_cos[:, :, :T], self.rope_sin[:, :, :T]
        v1 = None
        for b in self.blocks:
            x, v1 = b(x, cos, sin, v1)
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
    def __init__(self, params, lr=0.02, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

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
                p.add_(upd.to(p.dtype), alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)


# ----------------------------------------------------------------------------- train
@torch.no_grad()
def eval_loss(model, val_batches):
    model.eval()
    out = []
    for xb, yb in val_batches:
        logits, _ = model(xb, None)
        out.append(float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1)).item()))
    model.train()
    return sum(out) / len(out)


def lr_mult(step, steps, sched, warmup):
    if step <= warmup:
        return step / warmup
    if sched == "wsd":
        decay_start = int(steps * 0.8)
        return 1.0 if step <= decay_start else max(0.0, (steps - step) / max(1, steps - decay_start))
    prog = (step - warmup) / max(1, steps - warmup)                     # harness: cosine to 0.1x
    return 0.1 + 0.5 * 0.9 * (1.0 + math.cos(math.pi * prog))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/e/AI_ML/Prac/NanoGpt/shakespeare_input.txt")
    ap.add_argument("--out", required=True)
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
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    train_tok, val_tok, vocab = load_shakespeare(Path(a.data))
    torch.manual_seed(a.seed)
    train_rng = np.random.default_rng(a.seed)
    val_rng = np.random.default_rng(a.seed + 99991)
    c = Cfg(block_size=a.block_size, vocab_size=vocab, qk_norm=a.qk_norm, vres=a.vres, relu2=a.relu2, moe=a.moe)
    model = GPT(c)
    n_params = sum(p.numel() for p in model.parameters())
    val_batches = [sample_batch(val_tok, a.batch_size, a.block_size, val_rng) for _ in range(a.eval_batches)]

    if a.opt == "adamw":
        dec = [p for p in model.parameters() if p.dim() >= 2]
        nodec = [p for p in model.parameters() if p.dim() < 2]
        opts = [torch.optim.AdamW([{"params": dec, "weight_decay": 0.1}, {"params": nodec, "weight_decay": 0.0}],
                                  lr=a.lr, betas=(0.9, 0.95))]
        base_lrs = [a.lr]
    else:
        muon_p, adam_dec, adam_nodec = [], [], []
        for name, p in model.named_parameters():
            if name.startswith("blocks.") and p.dim() == 2 and ".router." not in name:
                muon_p.append(p)
            elif p.dim() >= 2:
                adam_dec.append(p)                                   # tied wte/lm_head, routers
            else:
                adam_nodec.append(p)                                 # norms, v_lambda
        opts = [Muon(muon_p, lr=a.muon_lr),
                torch.optim.AdamW([{"params": adam_dec, "weight_decay": 0.1},
                                   {"params": adam_nodec, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95))]
        base_lrs = [a.muon_lr, a.lr]
    moes = [m for m in model.modules() if isinstance(m, MoE)]

    warmup = max(10, int(a.steps * 0.08))
    curve = [{"step": 0, "val_loss": round(eval_loss(model, val_batches), 5)}]
    t0, diverged, last = time.monotonic(), False, float("nan")
    loads = []
    for step in range(1, a.steps + 1):
        m = lr_mult(step, a.steps, a.sched, warmup)
        for opt, blr in zip(opts, base_lrs, strict=True):
            for pg in opt.param_groups:
                pg["lr"] = blr * m
        xb, yb = sample_batch(train_tok, a.batch_size, a.block_size, train_rng)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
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
        last = float(loss.item())
        if moes and step > a.steps - 50:
            ld = torch.stack([mo.last_load for mo in moes])
            loads.append(float((ld.max(1).values / ld.mean(1)).mean()))
        if step % a.eval_interval == 0 or step == a.steps:
            vl = eval_loss(model, val_batches)
            if not math.isfinite(vl):
                diverged = True
                break
            curve.append({"step": step, "val_loss": round(vl, 5), "elapsed_s": round(time.monotonic() - t0, 2)})
    wall = time.monotonic() - t0
    res = {"ok": not diverged, "args": vars(a), "n_params": n_params, "final_val_loss": curve[-1]["val_loss"],
           "final_train_loss": round(last, 5), "wall_s": round(wall, 2),
           "tokens_per_sec": round(curve[-1]["step"] * a.batch_size * a.block_size / max(wall, 1e-3), 1),
           "moe_max_over_mean_load": round(sum(loads) / len(loads), 3) if loads else None, "curve": curve}
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("ok", "n_params", "final_val_loss", "wall_s", "tokens_per_sec",
                                         "moe_max_over_mean_load")}))


if __name__ == "__main__":
    main()

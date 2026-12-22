"""Tier 3 Real NanoGPT-Style Char-LM Benchmark on data/shakespeare_input.txt.

Modern Transformer block matching the project's architecture (RMSNorm, RoPE, QK-Norm, SwiGLU)
with unfused Q/K/V and gate/up Linear layers so every optimizer receives clean 2D matrices.
Supports both:
  - WSD / cosine LR decay schedule (realistic pretraining), AND
  - Constant LR (exposes late-stage overshooting and EoS stability without decay crutch).

Logs held-out validation cross-entropy (nats/token), optimizer step latency, and optimizer
state memory overhead relative to model parameters.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import MuonOpt, NorMuonOpt, ExactShampooOpt
from optimizers import (
    CurvPolarOpt,
    RiccatiCurvOpt,
    SubspaceCurvOpt,
    LieSecantOpt,
    HarmonicRiccatiOpt,
    SubspaceRiccatiOpt,
    RiemMuonOpt,
    TraceCurvPolarOpt,
    CentralFlowMuonOpt,
    CurvLeadMuonOpt,
    CoherSpecOpt,
    DualPolarOpt,
    EoSMuonOpt,
    DynaSpecOpt,
    WienerEoSOpt,
    MPPolarOpt,
    SchattenMuonOpt,
    CoherEoSOpt,
    PreCurvPolarOpt,
    PolarGGNOpt,
    CurvionOpt,
    ScalablePolarGGNOpt,
    SpikedGGNPolarOpt,
)


DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "shakespeare_input.txt"


def load_shakespeare(path: Path = DATA_PATH):
    text = path.read_text(encoding="utf-8", errors="ignore")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = np.fromiter((stoi[ch] for ch in text), dtype=np.int64, count=len(text))
    n_val = max(4096, int(len(data) * 0.1))
    return data[:-n_val], data[-n_val:], len(chars)


def sample_batch(tokens: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator):
    starts = rng.integers(0, len(tokens) - block_size - 1, size=batch_size)
    x = np.stack([tokens[s : s + block_size] for s in starts])
    y = np.stack([tokens[s + 1 : s + 1 + block_size] for s in starts])
    return torch.from_numpy(x), torch.from_numpy(y)


class RMSNorm(nn.Module):
    def __init__(self, ndim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, nh, T, hs)
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttn(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.hs = n_embd // n_head
        self.wq = nn.Linear(n_embd, n_embd, bias=False)
        self.wk = nn.Linear(n_embd, n_embd, bias=False)
        self.wv = nn.Linear(n_embd, n_embd, bias=False)
        self.wo = nn.Linear(n_embd, n_embd, bias=False)
        self.q_norm = RMSNorm(self.hs)
        self.k_norm = RMSNorm(self.hs)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.q_norm(self.wq(x).view(B, T, self.n_head, self.hs)).transpose(1, 2)
        k = self.k_norm(self.wk(x).view(B, T, self.n_head, self.hs)).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_head, self.hs).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        hid = int(8 * n_embd / 3)
        hid = ((hid + 31) // 32) * 32
        self.w_gate = nn.Linear(n_embd, hid, bias=False)
        self.w_up = nn.Linear(n_embd, hid, bias=False)
        self.w_down = nn.Linear(hid, n_embd, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.ln1 = RMSNorm(n_embd)
        self.attn = CausalSelfAttn(n_embd, n_head)
        self.ln2 = RMSNorm(n_embd)
        self.mlp = SwiGLU(n_embd)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int, block_size: int = 128, n_layer: int = 4, n_head: int = 4, n_embd: int = 128):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying

        hs = n_embd // n_head
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hs, 2).float() / hs))
        t = torch.arange(block_size).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.wte(idx)
        cos = self.cos[:, :, :T, :]
        sin = self.sin[:, :, :T, :]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.lm_head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def optimizer_state_bytes(opt: torch.optim.Optimizer) -> int:
    total = 0
    for st in opt.state.values():
        for v in st.values():
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
    return total


def build_lm_optimizer(model: MiniGPT, name: str, lr: float, adam_lr: float = 3e-3, wd: float = 0.01):
    block_mats = []
    other_decay = []
    other_nodecay = []
    for pn, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pn.startswith("blocks.") and p.ndim == 2:
            block_mats.append(p)
        elif p.ndim >= 2:
            other_decay.append(p)
        else:
            other_nodecay.append(p)

    if name == "AdamW":
        return torch.optim.AdamW(
            [
                {"params": block_mats + other_decay, "weight_decay": wd},
                {"params": other_nodecay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.95),
        )

    groups = [
        {"params": block_mats, "use_matrix": True, "weight_decay": wd},
        {"params": other_decay, "use_matrix": False, "weight_decay": wd, "adam_lr": adam_lr},
        {"params": other_nodecay, "use_matrix": False, "weight_decay": 0.0, "adam_lr": adam_lr},
    ]
    if name == "Muon":
        return MuonOpt(groups, lr=lr, momentum=0.95, weight_decay=wd, adam_lr=adam_lr)
    if name == "Muon_b0.90":
        return MuonOpt(groups, lr=lr, momentum=0.90, weight_decay=wd, adam_lr=adam_lr)
    if name == "Muon_b0.85":
        return MuonOpt(groups, lr=lr, momentum=0.85, weight_decay=wd, adam_lr=adam_lr)
    if name == "Muon_b0.80":
        return MuonOpt(groups, lr=lr, momentum=0.80, weight_decay=wd, adam_lr=adam_lr)
    if name == "NorMuon":
        return NorMuonOpt(groups, lr=lr, momentum=0.95, beta2=0.95, weight_decay=wd, adam_lr=adam_lr)
    if name == "NorMuon_b0.85":
        return NorMuonOpt(groups, lr=lr, momentum=0.85, beta2=0.95, weight_decay=wd, adam_lr=adam_lr)
    if name == "Shampoo":
        return ExactShampooOpt(groups, lr=lr, beta1=0.9, beta2=0.95, update_freq=10, weight_decay=wd, adam_lr=adam_lr)
    if name == "CurvPolar":
        return CurvPolarOpt(groups, lr=lr, beta1=0.9, beta2=0.95, gamma=1.0, col_scale=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiccatiSoft":
        return RiccatiCurvOpt(groups, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, trust_mode="soft_norm", trust_cap=1.0, update_freq=2, weight_decay=wd, adam_lr=adam_lr)
    if name == "SubspaceCurv":
        return SubspaceCurvOpt(groups, lr=lr, beta1=0.9, beta2=0.95, rank=16, gamma=1.0, weight_decay=wd, adam_lr=adam_lr)
    if name == "HarmonicRiccati":
        return HarmonicRiccatiOpt(groups, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, alpha_n=0.5, update_freq=4, col_riccati=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "SubspaceRiccati":
        return SubspaceRiccatiOpt(groups, lr=lr, beta1=0.9, beta_w=0.9, beta2=0.95, rank=16, alpha_n=0.5, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiemMuonInnov":
        return RiemMuonOpt(groups, lr=lr, beta1=0.95, beta2=0.95, metric="innovation", right_mode="col", power=1.0, reg=1e-2, update_freq=5, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiemMuonInnov2S":
        return RiemMuonOpt(groups, lr=lr, beta1=0.95, beta2=0.95, metric="innovation", right_mode="full", power=1.0, reg=1e-2, update_freq=5, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiemMuonRic":
        return RiemMuonOpt(groups, lr=lr, beta1=0.95, beta_w=0.9, beta2=0.95, metric="riccati", right_mode="col", power=1.0, reg=1e-2, update_freq=5, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiemMuonFisher":
        return RiemMuonOpt(groups, lr=lr, beta1=0.95, beta2=0.95, metric="fisher", right_mode="col", power=1.0, reg=1e-2, update_freq=5, weight_decay=wd, adam_lr=adam_lr)
    if name == "TraceCurvPolar":
        return TraceCurvPolarOpt(groups, lr=lr, beta1=0.95, beta2=0.95, alpha=0.5, reg=1e-3, weight_decay=wd, adam_lr=adam_lr)
    if name == "CentralFlowMuon":
        return CentralFlowMuonOpt(groups, lr=lr, beta1=0.9, beta_c=0.7, weight_decay=wd, adam_lr=adam_lr)
    if name == "CurvLeadMuon":
        return CurvLeadMuonOpt(groups, lr=lr, beta1=0.95, beta_y=0.75, lam_c=1.0, layer_eos=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "CurvLeadNoEoS":
        return CurvLeadMuonOpt(groups, lr=lr, beta1=0.95, beta_y=0.75, lam_c=1.0, layer_eos=False, weight_decay=wd, adam_lr=adam_lr)
    if name == "CoherSpec":
        return CoherSpecOpt(groups, lr=lr, beta_fast=0.7, beta_slow=0.95, strength=0.8, lead=0.3, weight_decay=wd, adam_lr=adam_lr)
    if name == "DualPolar":
        return DualPolarOpt(groups, lr=lr, beta_fast=0.7, beta_slow=0.96, w_fast=0.5, weight_decay=wd, adam_lr=adam_lr)
    if name == "EoSMuon":
        return EoSMuonOpt(groups, lr=lr, beta1=0.95, beta_y=0.75, lam_c=0.0, layer_eos=True, neuron_eos=0.0, weight_decay=wd, adam_lr=adam_lr)
    if name == "EoSMuonNeuron":
        return EoSMuonOpt(groups, lr=lr, beta1=0.95, beta_y=0.75, lam_c=0.0, layer_eos=True, neuron_eos=0.5, col_eos=0.5, weight_decay=wd, adam_lr=adam_lr)
    if name == "DynaSpec":
        return DynaSpecOpt(groups, lr=lr, beta1=0.95, beta_y=0.80, beta2=0.95, gamma=0.5, layer_eos=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "DynaSpecNoLayer":
        return DynaSpecOpt(groups, lr=lr, beta1=0.95, beta_y=0.80, beta2=0.95, gamma=0.5, layer_eos=False, weight_decay=wd, adam_lr=adam_lr)
    if name == "EoSMuonLead":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=0.3, layer_eos=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "EoSLead_JL16":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=0.3, layer_eos=True, jl_rank=16, weight_decay=wd, adam_lr=adam_lr)
    if name == "EoSLeadNor_JL16":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=0.3, layer_eos=True, jl_rank=16, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "EoSLead0.5_JL16":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=0.5, layer_eos=True, jl_rank=16, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "LeadOnly0.3":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=0.3, layer_eos=False, weight_decay=wd, adam_lr=adam_lr)
    if name == "WienerEoS":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=None, lam_max=0.6, layer_eos=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "WienerEoS_JL16":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=None, lam_max=0.6, layer_eos=True, jl_rank=16, weight_decay=wd, adam_lr=adam_lr)
    if name == "WienerEoS_Nor":
        return WienerEoSOpt(groups, lr=lr, fixed_lam=None, lam_max=0.6, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "MPPolar":
        return MPPolarOpt(groups, lr=lr, beta1=0.85, c_mp=0.5, norm_match=False, layer_eos=False, weight_decay=wd, adam_lr=adam_lr)
    if name == "MPPolarMatch":
        return MPPolarOpt(groups, lr=lr, beta1=0.85, c_mp=0.5, norm_match=True, layer_eos=False, weight_decay=wd, adam_lr=adam_lr)
    if name == "MPPolarEoSNor":
        return MPPolarOpt(groups, lr=lr, beta1=0.85, c_mp=0.5, norm_match=True, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "Schatten3":
        return SchattenMuonOpt(groups, lr=lr, beta1=0.85, mode="schatten3", weight_decay=wd, adam_lr=adam_lr)
    if name == "Schatten5":
        return SchattenMuonOpt(groups, lr=lr, beta1=0.85, mode="schatten5", weight_decay=wd, adam_lr=adam_lr)
    if name == "CoherEoS_b85":
        return CoherEoSOpt(groups, lr=lr, beta_fast=0.65, beta_slow=0.85, strength=0.5, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "EoS_b85_Nor":
        return WienerEoSOpt(groups, lr=lr, beta1=0.85, fixed_lam=0.0, layer_eos=True, jl_rank=16, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "AdaPolar_p1":
        return PreCurvPolarOpt(groups, lr=lr, beta1=0.85, mode="ada", power=1.0, weight_decay=wd, adam_lr=adam_lr)
    if name == "AdaPolar_p05":
        return PreCurvPolarOpt(groups, lr=lr, beta1=0.85, mode="ada", power=0.5, weight_decay=wd, adam_lr=adam_lr)
    if name == "InnovPolar_p1":
        return PreCurvPolarOpt(groups, lr=lr, beta1=0.85, mode="innov", power=1.0, weight_decay=wd, adam_lr=adam_lr)
    if name == "InnovPolar_p05":
        return PreCurvPolarOpt(groups, lr=lr, beta1=0.85, mode="innov", power=0.5, weight_decay=wd, adam_lr=adam_lr)
    if name == "KronInnovPolar":
        return PreCurvPolarOpt(groups, lr=lr, beta1=0.85, mode="kron_innov", power=1.0, weight_decay=wd, adam_lr=adam_lr)
    if name == "RiccatiPrePolar":
        return PreCurvPolarOpt(groups, lr=lr, beta1=0.85, mode="riccati", power=0.5, weight_decay=wd, adam_lr=adam_lr)
    if name == "PolarGGN_p25":
        return PolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.25, reg=1e-2, update_freq=10, weight_decay=wd, adam_lr=adam_lr)
    if name == "PolarGGN_p50":
        return PolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.50, reg=1e-2, update_freq=10, weight_decay=wd, adam_lr=adam_lr)
    if name == "GGNMuon_p25":
        return ScalablePolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.25, reg=1e-2, update_freq=10, scalable=True, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "GGNMuon_p50":
        return ScalablePolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.50, reg=1e-2, update_freq=10, scalable=True, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "GGNMuon_Pure50":
        return ScalablePolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.50, reg=1e-2, update_freq=10, scalable=True, layer_eos=False, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "GGNMuon_InOnly":
        return ScalablePolarGGNOpt(model, groups, lr=lr, beta1=0.85, power=0.50, reg=1e-2, update_freq=10, scalable=True, ggn_side="input", layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "CurvionFast":
        return CurvionOpt(groups, lr=lr, beta1=0.85, pre_power=0.5, pre_mode="ada", use_coherence=False, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "CurvionMatrix":
        return CurvionOpt(groups, lr=lr, beta1=0.85, pre_power=0.5, pre_mode="ada", use_coherence=True, coher_strength=0.4, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "SpikedGGN_r16":
        return SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=16, power=0.35, update_freq=2, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "SpikedGGN_r16_Pure":
        return SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=16, power=0.35, update_freq=2, layer_eos=False, row_norm=False, weight_decay=wd, adam_lr=adam_lr)
    if name == "SpikedGGN_r16_p50":
        return SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=16, power=0.50, update_freq=2, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "SpikedGGN_r24_Pure":
        return SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=24, power=0.35, update_freq=4, layer_eos=False, row_norm=False, weight_decay=wd, adam_lr=adam_lr)
    if name == "SpikedGGN_r16_f4":
        return SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=16, power=0.35, update_freq=4, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "SpikedGGN_r16_f1":
        return SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=16, power=0.35, update_freq=1, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "SpikedGGN_r24_f1":
        return SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=24, power=0.35, update_freq=1, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    if name == "SpikedGGN_v2":
        return SpikedGGNPolarOpt(model, groups, lr=lr, beta1=0.85, rank=16, power=0.25, diag_bulk=True, diag_power=0.25, update_freq=2, layer_eos=True, row_norm=True, weight_decay=wd, adam_lr=adam_lr)
    raise ValueError(name)


def run_lm_arm(
    opt_name: str,
    lr: float,
    steps: int = 400,
    seed: int = 0,
    schedule: str = "wsd",
    n_layer: int = 4,
    n_embd: int = 128,
    batch_size: int = 32,
    block_size: int = 128,
):
    tr_toks, va_toks, vocab_size = load_shakespeare()
    torch.manual_seed(seed)
    model = MiniGPT(vocab_size=vocab_size, block_size=block_size, n_layer=n_layer, n_head=4, n_embd=n_embd)
    opt = build_lm_optimizer(model, opt_name, lr=lr, adam_lr=3e-3, wd=0.01)

    for pg in opt.param_groups:
        pg["base_lr"] = pg["lr"]
        if "adam_lr" in pg:
            pg["base_adam_lr"] = pg["adam_lr"]

    # Fixed validation batches for zero-variance evaluation across optimizers
    val_rng = np.random.default_rng(2026)
    val_batches = [sample_batch(va_toks, batch_size, block_size, val_rng) for _ in range(12)]
    tr_rng = np.random.default_rng(seed + 100)

    def eval_val():
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for vx, vy in val_batches:
                _, lv = model(vx, vy)
                tot += float(lv.item())
        model.train()
        return tot / len(val_batches)

    warmup = max(10, int(0.05 * steps))
    decay_start = int(0.8 * steps)

    def lr_mult(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if schedule == "constant":
            return 1.0
        if step < decay_start:
            return 1.0
        prog = (step - decay_start) / max(1, steps - decay_start)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    t0 = time.perf_counter()
    opt_time = 0.0
    val_hist = []
    diverged = False

    for step in range(steps):
        mult = lr_mult(step)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * mult
            if "base_adam_lr" in pg:
                pg["adam_lr"] = pg["base_adam_lr"] * mult

        x, y = sample_batch(tr_toks, batch_size, block_size, tr_rng)
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if not math.isfinite(float(loss.item())):
            diverged = True
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        ts = time.perf_counter()
        opt.step()
        opt_time += time.perf_counter() - ts

        if (step + 1) % 100 == 0 or step == steps - 1:
            vl = eval_val()
            val_hist.append(round(vl, 4))

    total_s = time.perf_counter() - t0
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    state_bytes = optimizer_state_bytes(opt)
    if hasattr(opt, "remove_hooks"):
        opt.remove_hooks()
    return {
        "val": float("inf") if diverged else val_hist[-1],
        "best_val": min(val_hist) if val_hist else float("inf"),
        "val_hist": val_hist,
        "ms_per_step": round(1e3 * total_s / steps, 2),
        "opt_ms_per_step": round(1e3 * opt_time / steps, 2),
        "mem_ratio": round(state_bytes / max(param_bytes, 1), 2),
        "diverged": diverged,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opts", nargs="+", default=["AdamW", "Muon", "NorMuon", "EoSMuon", "DynaSpec", "CoherSpec"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=96)
    ap.add_argument("--schedule", choices=["wsd", "constant"], default="wsd")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    lr_grids = {
        "AdamW": [2e-3, 5e-3],
        "Muon": [1.5e-2, 3e-2],
        "Muon_b0.90": [1.5e-2, 3e-2],
        "Muon_b0.85": [1.5e-2, 3e-2],
        "Muon_b0.80": [1.5e-2, 3e-2],
        "NorMuon": [1.5e-2, 3e-2],
        "NorMuon_b0.85": [1.5e-2, 3e-2],
        "Shampoo": [5e-3, 1.5e-2],
        "CurvPolar": [1.5e-2, 3e-2],
        "RiccatiSoft": [3e-2, 1e-1],
        "SubspaceCurv": [1.5e-2, 3e-2],
        "HarmonicRiccati": [2e-2, 5e-2],
        "SubspaceRiccati": [1.5e-2, 3e-2],
        "RiemMuonInnov": [1.5e-2, 3e-2],
        "RiemMuonInnov2S": [1.5e-2, 3e-2],
        "RiemMuonRic": [1.5e-2, 3e-2],
        "RiemMuonFisher": [1.5e-2, 3e-2],
        "TraceCurvPolar": [1.5e-2, 3e-2],
        "CentralFlowMuon": [2e-2, 4e-2],
        "CurvLeadMuon": [1.5e-2, 3e-2],
        "CurvLeadNoEoS": [1.5e-2, 3e-2],
        "CoherSpec": [2e-2, 4e-2],
        "DualPolar": [2e-2, 4e-2],
        "EoSMuon": [1.5e-2, 3e-2],
        "EoSMuonNeuron": [1.5e-2, 3e-2],
        "DynaSpec": [1.5e-2, 3e-2],
        "DynaSpecNoLayer": [1.5e-2, 3e-2],
        "EoSMuonLead": [1.5e-2, 3e-2],
        "EoSLead_JL16": [1.5e-2, 3e-2],
        "EoSLeadNor_JL16": [1.5e-2, 3e-2],
        "EoSLead0.5_JL16": [1.5e-2, 3e-2],
        "LeadOnly0.3": [1.5e-2, 3e-2],
        "WienerEoS": [1.5e-2, 3e-2],
        "WienerEoS_JL16": [1.5e-2, 3e-2],
        "WienerEoS_Nor": [1.5e-2, 3e-2],
        "MPPolar": [1.5e-2, 3e-2],
        "MPPolarMatch": [1.5e-2, 3e-2],
        "MPPolarEoSNor": [1.5e-2, 3e-2],
        "Schatten3": [1.5e-2, 3e-2],
        "Schatten5": [1.5e-2, 3e-2],
        "CoherEoS_b85": [1.5e-2, 3e-2],
        "EoS_b85_Nor": [1.5e-2, 3e-2],
        "AdaPolar_p1": [1.5e-2, 3e-2],
        "AdaPolar_p05": [1.5e-2, 3e-2],
        "InnovPolar_p1": [1.5e-2, 3e-2],
        "InnovPolar_p05": [1.5e-2, 3e-2],
        "KronInnovPolar": [1.5e-2, 3e-2],
        "RiccatiPrePolar": [1.5e-2, 3e-2],
        "PolarGGN_p25": [1.5e-2, 3e-2],
        "PolarGGN_p50": [1.5e-2, 3e-2],
        "GGNMuon_p25": [1.5e-2, 3e-2],
        "GGNMuon_p50": [1.5e-2, 3e-2],
        "GGNMuon_Pure50": [1.5e-2, 3e-2],
        "GGNMuon_InOnly": [1.5e-2, 3e-2],
        "CurvionFast": [1.5e-2, 3e-2],
        "CurvionMatrix": [1.5e-2, 3e-2],
        "SpikedGGN_r16": [1.5e-2, 3e-2],
        "SpikedGGN_r16_Pure": [1.5e-2, 3e-2],
        "SpikedGGN_r16_p50": [1.5e-2, 3e-2],
        "SpikedGGN_r24_Pure": [1.5e-2, 3e-2],
        "SpikedGGN_r16_f4": [1.5e-2, 3e-2],
        "SpikedGGN_r16_f1": [1.5e-2, 3e-2],
        "SpikedGGN_r24_f1": [1.5e-2, 3e-2],
    }

    print(
        f"=== TIER 3 NanoGPT Char-LM ({args.steps} steps, L={args.n_layer} C={args.n_embd} "
        f"T={args.block_size} B={args.batch_size}, sched={args.schedule}, seed={args.seed}) ===",
        flush=True,
    )
    results = {}
    for opt_name in args.opts:
        best = None
        best_lr = None
        for lr in lr_grids[opt_name]:
            r = run_lm_arm(
                opt_name, lr, steps=args.steps, seed=args.seed, schedule=args.schedule,
                n_layer=args.n_layer, n_embd=args.n_embd,
                batch_size=args.batch_size, block_size=args.block_size,
            )
            if best is None or r["val"] < best["val"]:
                best = r
                best_lr = lr
        results[opt_name] = {"best_lr": best_lr, **best}
        print(
            f"  {opt_name:16s} | lr={best_lr:<6g} | val={best['val']:.4f} (best={best['best_val']:.4f}) "
            f"| {best['ms_per_step']:5.1f}ms/st (opt {best['opt_ms_per_step']:4.1f}ms) "
            f"| mem={best['mem_ratio']:.2f}x | hist={best['val_hist']}",
            flush=True,
        )

    out_name = args.out if args.out else f"results_tier3_{args.schedule}_s{args.seed}.json"
    out_path = Path(__file__).parent / out_name
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Tier 3 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()

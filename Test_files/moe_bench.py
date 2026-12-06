"""
Micro-benchmark of one MLP layer (forward + backward, torch.compile, bf16 autocast) at Run 4 size:
dense SwiGLU vs MoE with the old shared trash row vs MoE with one trash row per assignment.

$ python Test_files/moe_bench.py            (on a GPU; ~3 min including compiles)

"balanced" routing is the random init; "skewed" tilts the router toward experts 0 and 1 so that about half
the assignments overflow their capacity, like the Run 4 benchmark (drop ~60%).
"""

import math
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import ExpertLinear, GPTConfig, MoEMLP, SwiGLUMLP  # noqa: E402


class SharedTrashMoE(MoEMLP):
    """The first Run 4 version: every dropped assignment goes to ONE shared trash row."""

    def forward(self, x):
        B, T, C = x.size()
        N, E, k = B * T, self.n_expert, self.top_k
        xf = x.reshape(N, C)
        logits = F.linear(xf.float(), self.router.weight.float())
        probs = logits.softmax(dim=-1)
        top_w, top_i = probs.topk(k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        cap = min(N, math.ceil(self.capacity_factor * N * k / E)) if self.training else N
        onehot = F.one_hot(top_i.t().reshape(-1), E)
        pos = (onehot.cumsum(dim=0) * onehot).sum(dim=-1) - 1
        pos = pos.view(k, N).t()
        keep = pos < cap
        trash = E * cap
        slot = torch.where(keep, top_i * cap + pos, torch.full_like(pos, trash)).reshape(-1)
        buf = xf.new_zeros(E * cap + 1, C)
        buf = buf.index_copy(0, slot, xf.repeat_interleave(k, dim=0))
        h = self.c_fc(buf[:trash].view(E, cap, C))
        gate, up = h.chunk(2, dim=-1)
        h = self.c_proj(F.silu(gate) * up)
        out = torch.cat((h.reshape(E * cap, C), h.new_zeros(1, C)), dim=0)
        y = out[slot].view(N, k, C)
        y = (y * top_w.unsqueeze(-1).to(y.dtype)).sum(dim=1)
        f = onehot.float().mean(dim=0)
        lb_loss = E * (f * probs.mean(dim=0)).sum()
        z_loss = torch.logsumexp(logits, dim=-1).square().mean()
        return y.view(B, T, C), (lb_loss, z_loss, (1.0 - keep.float().mean()).detach())


def bench(name, module, skew, steps=20, B=32, T=1024, C=1024):
    torch.manual_seed(0)
    module = module.cuda().train()
    for m in module.modules():
        if isinstance(m, (ExpertLinear, torch.nn.Linear)):
            torch.nn.init.normal_(m.weight, std=0.02)
    x = torch.randn(B, T, C, device="cuda")
    if skew:  # a shared direction in x that the router maps onto experts 0 and 1
        direction = torch.ones(C, device="cuda") / math.sqrt(C)
        x = x + 3.0 * direction
        with torch.no_grad():
            module.router.weight[:2] += 0.2 * direction
    x.requires_grad_(True)
    f = torch.compile(module)
    drop = float("nan")
    for i in range(steps + 3):  # 3 warm-up iterations (compile)
        if i == 3:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", torch.bfloat16):
            out = f(x)
            y, stats = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
            loss = y.float().square().mean()
            if stats is not None:
                loss = loss + 0.01 * stats[0] + 0.001 * stats[1]
                drop = stats[2].item() if i == steps + 2 else drop
        loss.backward()
        x.grad = None
        module.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    ms = (time.time() - t0) / steps * 1000
    # one optimizer step = 12 layers x 16 micro-batches of 32 x 1024 tokens
    print(f"{name:28s} {ms:8.1f} ms/layer/micro-step | x192 = {ms * 192 / 1000:5.2f} s per optimizer step"
          + (f" | drop {drop * 100:4.1f}%" if stats is not None else ""), flush=True)


if __name__ == "__main__":
    assert torch.cuda.is_available(), "run this on the GPU runtime"
    torch.set_float32_matmul_precision("high")
    cfg = GPTConfig(n_layer=12, n_head=16, n_embd=1024, norm="rmsnorm", mlp="moe", pos_emb="rope")
    dense_cfg = GPTConfig(n_layer=12, n_head=16, n_embd=1024, norm="rmsnorm", mlp="swiglu", pos_emb="rope")
    print(torch.cuda.get_device_name(), "| torch", torch.__version__)
    bench("dense SwiGLU (reference)", SwiGLUMLP(dense_cfg), skew=False)
    for skew in (False, True):
        label = "skewed" if skew else "balanced"
        bench(f"MoE shared trash, {label}", SharedTrashMoE(cfg), skew)
        bench(f"MoE own trash,    {label}", MoEMLP(cfg), skew)

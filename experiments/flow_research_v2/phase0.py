"""Phase 0 diagnostics on trained r5h checkpoints: loop dynamics, routing across loop steps, grads.

usage: py.sh phase0.py ckpt/R5_BASE_1337.pt [ckpt/ODEF_1337.pt ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r5h  # noqa: E402

torch.set_num_threads(2)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = r5h.Cfg(**ck["cfg"])
    m = r5h.GPT(c)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, c


def cos(a, b):
    return F.cosine_similarity(a.flatten(0, 1), b.flatten(0, 1), dim=-1).mean().item()


def tok_norm(a):
    return a.norm(dim=-1).mean().item()


@torch.no_grad()
def dynamics(m, xb, r):
    trace = []
    recs = []
    moes = [b.mlp for b in m.blocks[m.c.prelude:m.c.prelude + m.c.recur]]
    for mo in moes:
        mo.record = []
    logits, _, _ = m(xb, None, r=r, trace=trace)
    for mo in moes:
        recs.append(mo.record)
        mo.record = None
    out = {"r": r}
    vs = [t["h"] - t["h_prev"] for t in trace]
    out["h_norm"] = [round(tok_norm(t["h"]), 3) for t in trace]
    out["v_norm"] = [round(tok_norm(v), 3) for v in vs]
    out["v_ratio"] = [round(tok_norm(vs[i + 1]) / max(tok_norm(vs[i]), 1e-9), 3) for i in range(len(vs) - 1)]
    out["cos_v"] = [round(cos(vs[i], vs[i + 1]), 3) for i in range(len(vs) - 1)]
    if trace[0]["v"] is not None:
        out["field_norm"] = [round(tok_norm(t["v"]), 3) for t in trace]
    # routing across loop steps, per recurrent MoE layer
    rout = []
    for li, rec in enumerate(recs):
        top1 = [ti[:, 0] for ti, _ in rec]
        sets = [ti for ti, _ in rec]
        probs = [p for _, p in rec]
        flip = [round((top1[i] != top1[i + 1]).float().mean().item(), 3) for i in range(r - 1)]
        overlap = []
        for i in range(r - 1):
            a, b = sets[i], sets[i + 1]
            ov = ((a[:, :, None] == b[:, None, :]).any(-1).float().sum(-1) / a.size(1)).mean().item()
            overlap.append(round(ov, 3))
        kl = [round(F.kl_div(probs[i + 1].clamp_min(1e-9).log(), probs[i], reduction="batchmean").item(), 4)
              for i in range(r - 1)]
        use_ent = []
        for i in range(r):
            cnt = torch.bincount(sets[i].flatten(), minlength=m.c.n_experts).float()
            pp = cnt / cnt.sum()
            use_ent.append(round(float(-(pp * pp.clamp_min(1e-9).log()).sum() / np.log(m.c.n_experts)), 3))
        maxp = [round(p.max(-1).values.mean().item(), 3) for p in probs]
        rout.append(dict(layer=m.c.prelude + li, top1_flip=flip, top2_overlap=overlap, kl_next=kl,
                         usage_entropy_norm=use_ent, mean_max_prob=maxp))
    out["routing"] = rout
    return out, logits


@torch.no_grad()
def contraction(m, xb, r, eps=1e-2, n_dir=2):
    """finite-difference gain of one loop step map h -> h' along random directions, at each step i."""
    c = m.c
    B, T = xb.shape
    cos_, sin_ = m.rope_cos[:, :, :T], m.rope_sin[:, :, :T]
    x = m.wte(xb)
    v1 = None
    for b in m.blocks[:c.prelude]:
        x, v1 = b(x, cos_, sin_, v1, None)
    e = x
    ode = c.loop in ("ode_flow", "ode_pure")

    def step(h, i):
        if not ode:
            u = m.inj_norm(h + e)
            return m.run_recur(u, cos_, sin_, v1, None)
        u = m.inj_norm(h + e)
        if c.loop == "ode_flow":
            u = m.extra["time_film"](u, torch.full((1,), (i + 0.5) / r))
        out = m.run_recur(u, cos_, sin_, v1, None)
        return h + (F.softplus(m.extra_p["ode_scale"]) / r) * (out - u)

    h = e
    gains = []
    g = torch.Generator().manual_seed(0)
    for i in range(r):
        hn = step(h, i)
        gs = []
        for _ in range(n_dir):
            d = torch.randn(h.shape, generator=g)
            d = d / d.norm(dim=-1, keepdim=True) * h.norm(dim=-1, keepdim=True) * eps
            hp = step(h + d, i)
            gs.append(((hp - hn).norm(dim=-1) / d.norm(dim=-1)).mean().item())
        gains.append(round(float(np.mean(gs)), 3))
        h = hn
    return gains


def grad_report(m, xb, yb):
    m.train()
    torch.manual_seed(0)
    trace_h = []
    # gradient norms by group after one training-mode fwd/bwd at r=4, bptt=2
    _, ce, out = m(xb, yb, r=4, bptt=2)
    m.zero_grad()
    out["total"].backward()
    groups = {}
    for n, p in m.named_parameters():
        if p.grad is None:
            continue
        if n.startswith("blocks."):
            bi = int(n.split(".")[1])
            key = "prelude" if bi < m.c.prelude else ("recur" if bi < m.c.prelude + m.c.recur else "coda")
            if "router" in n:
                key += "_router"
        elif n.startswith("extra"):
            key = n.split(".")[1]
        else:
            key = n.split(".")[0]
        groups[key] = groups.get(key, 0.0) + float(p.grad.norm() ** 2)
    m.eval()
    return {k: round(v ** 0.5, 4) for k, v in sorted(groups.items())}


def main():
    res = {}
    tr, va, vocab = r5h.load_shakespeare(r5h.ROOT / "data/shakespeare_input.txt")
    rng = np.random.default_rng(1)
    xb, yb = r5h.sample_batch(va, 16, 128, rng)
    for path in sys.argv[1:]:
        m, c = load(path)
        name = Path(path).stem
        rr = {}
        for r in (2, 4, 8):
            d, logits = dynamics(m, xb, r)
            d["val_ce_batch"] = round(F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1)).item(), 4)
            d["contraction_gain"] = contraction(m, xb, r)
            rr[str(r)] = d
        rr["grads"] = grad_report(m, xb, yb)
        if c.loop == "ode_flow":
            with torch.no_grad():
                film = m.extra["time_film"]
                fs = {}
                for r in (2, 4, 8):
                    sc = []
                    for i in range(r):
                        s, sh = film.net(r5h.sinusoidal_t(torch.full((1,), (i + 0.5) / r), film.in_dim)).chunk(2, -1)
                        sc.append([round(s.abs().mean().item(), 4), round(sh.abs().mean().item(), 4)])
                    fs[str(r)] = sc
                rr["film_scale_shift_absmean"] = fs
                # how much FiLM changes routing at the first recurrent MoE: compare top-1 with FiLM vs without
                trace = []
                B, T = xb.shape
                rr["learned_ode_scale"] = round(float(F.softplus(m.extra_p["ode_scale"])), 4)
        elif c.loop == "ode_pure":
            rr["learned_ode_scale"] = round(float(F.softplus(m.extra_p["ode_scale"])), 4)
        res[name] = rr
        print("=" * 30, name)
        for r in ("2", "4", "8"):
            d = rr[r]
            print(f" r={r} ce={d['val_ce_batch']} |h|={d['h_norm']} |v|={d['v_norm']} v_ratio={d['v_ratio']} "
                  f"cos_v={d['cos_v']} gain={d['contraction_gain']}")
            for ro in d["routing"]:
                print(f"   L{ro['layer']} flip={ro['top1_flip']} ov={ro['top2_overlap']} kl={ro['kl_next']} "
                      f"useH={ro['usage_entropy_norm']} maxp={ro['mean_max_prob']}")
        print(" grads", rr["grads"])
        for k in ("film_scale_shift_absmean", "learned_ode_scale"):
            if k in rr:
                print(" ", k, rr[k])
    out = HERE / "results" / ("phase0_" + "_".join(Path(p).stem for p in sys.argv[1:]) + ".json")
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()

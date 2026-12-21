"""Summarise results/res_<arm>_<seed>.json: mean val loss per arm, paired deltas, looping by r, and EMA/LAWA."""
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
if (HERE / "results").is_dir():
    HERE = HERE / "results"
NAMES = {
    "D": "baseline D (4L MoE, Muon+WSD)",
    "D5": "D + 5 layers (12L->14L stand-in)",
    "D7": "D + 7 layers (iso-compute loop)",
    "G": "D + head-wise sigmoid gated attn",
    "R1": "D + Muon rms (muon_lr=1e-3)",
    "R3": "D + Muon rms (muon_lr=3e-3)",
    "Lcat": "D + loop cat (1+2x2.5+1 = 7 eff)",
    "Ladd": "D + loop add (1+2x2.5+1 = 7 eff)",
    "L5cat": "5L + loop cat (1+3x2.5+1 = 9.5 eff)",
    "L5add": "5L + loop add (1+3x2.5+1 = 9.5 eff)",
    "D10": "D + 10 layers (iso-depth for L5)",
}
SEEDS = (1337, 1338, 1339)


def load(arm):
    out = {}
    for s in SEEDS:
        f = HERE / f"res_{arm}_{s}.json"
        if f.exists():
            out[s] = json.loads(f.read_text())
    return out


def paired_vals(a_map, r_map):
    common = [s for s in SEEDS if s in a_map and s in r_map]
    d = [a_map[s] - r_map[s] for s in common]
    if len(d) < 2:
        return None
    mean, sd = st.mean(d), st.stdev(d)
    se = sd / math.sqrt(len(d))
    return mean, se, (mean / se if se > 0 else float("inf")), len(d)


def paired(arm, ref):
    a, r = load(arm), load(ref)
    return paired_vals(
        {s: x["final_val_loss"] for s, x in a.items()},
        {s: x["final_val_loss"] for s, x in r.items()},
    )


print(
    f"{'arm':5} {'description':34} {'val loss (mean)':>15} {'seeds':>5} "
    f"{'params':>10} {'eff_d':>5} {'tok/s':>8} {'MoE load':>8}"
)
for arm, desc in NAMES.items():
    r = load(arm)
    if not r:
        continue
    vals = [x["final_val_loss"] for x in r.values()]
    tps = st.mean(x["tokens_per_sec"] for x in r.values())
    load_ = [x["moe_max_over_mean_load"] for x in r.values() if x.get("moe_max_over_mean_load")]
    first = next(iter(r.values()))
    eff_d = first.get("eff_depth", first["args"].get("n_layer", 4))
    print(
        f"{arm:5} {desc:34} {st.mean(vals):15.5f} {len(vals):5} {first['n_params']:10,} "
        f"{eff_d:5.1f} {tps:8.0f} {(f'{st.mean(load_):.2f}' if load_ else '-'):>8}"
    )

print("\nPaired deltas (same seeds; negative = better; |t| >= 2.5 ~ the Lab's confirmation bar):")
for arm, ref in (
    ("D5", "D"), ("D7", "D"), ("G", "D"), ("R1", "D"), ("R3", "D"),
    ("Lcat", "D"), ("Ladd", "D"), ("Lcat", "D7"), ("Ladd", "D7"), ("Lcat", "Ladd"),
    ("D10", "D"), ("L5cat", "D"), ("L5add", "D"), ("L5cat", "D5"), ("L5add", "D5"),
    ("L5cat", "D10"), ("L5add", "D10"), ("L5cat", "Lcat"), ("L5add", "Ladd"), ("L5cat", "L5add"),
):
    p = paired(arm, ref)
    if p:
        m, se, t, n = p
        print(f"  {arm:4} vs {ref:4}: {m:+.5f} ± {se:.5f}  t={t:+.2f}  (n={n})")

print("\nLooping: mean final val loss by r (trained on r in {1,2,3,4}):")
for arm in ("Lcat", "Ladd", "L5cat", "L5add"):
    r = load(arm)
    if not r:
        continue
    parts = []
    for rv in (1, 2, 4, 8):
        vs = [x["final_by_r"][str(rv)] for x in r.values() if "final_by_r" in x and str(rv) in x["final_by_r"]]
        if vs:
            parts.append(f"r={rv}: {st.mean(vs):.5f}")
    print(f"  {arm:4} | " + " | ".join(parts))

print("\nEMA / LAWA vs raw (paired deltas, same seeds; negative = better):")
print(f"  {'arm':5} {'step240 ema-raw':>24} {'step240 lawa-raw':>24} {'step300 ema-raw':>24} {'step300 lawa-raw':>24}")
for arm in NAMES:
    r = load(arm)
    if not r:
        continue
    cells = []
    for field in ("val_240", "final"):
        for kind in ("ema", "lawa"):
            a_m = {s: x[field][kind] for s, x in r.items() if x.get(field) and x[field].get(kind) is not None}
            r_m = {s: x[field]["raw"] for s, x in r.items() if x.get(field) and x[field].get("raw") is not None}
            p = paired_vals(a_m, r_m)
            if p:
                m, se, t, _ = p
                cells.append(f"{m:+.5f} (t={t:+.1f})")
            else:
                cells.append("-")
    print(f"  {arm:5} {cells[0]:>24} {cells[1]:>24} {cells[2]:>24} {cells[3]:>24}")

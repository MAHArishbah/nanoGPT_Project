"""Summarise res_<arm>_<seed>.json: mean val loss per arm and paired (same-seed) deltas vs a reference arm."""
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
if (HERE / "results").is_dir():
    HERE = HERE / "results"
NAMES = {
    "A": "baseline (AdamW, cosine)",
    "B": "+ QK-Norm + Value Residual",
    "M": "baseline + Muon + WSD",
    "C": "B + Muon + WSD",
    "E": "C + ReLU2 (iso-param)",
    "D": "C + MoE (layer 0 dense)",
}
SEEDS = (1337, 1338, 1339)


def load(arm):
    out = {}
    for s in SEEDS:
        f = HERE / f"res_{arm}_{s}.json"
        if f.exists():
            out[s] = json.loads(f.read_text())
    return out


def paired(arm, ref):
    a, r = load(arm), load(ref)
    common = [s for s in SEEDS if s in a and s in r]
    d = [a[s]["final_val_loss"] - r[s]["final_val_loss"] for s in common]
    if len(d) < 2:
        return None
    mean, sd = st.mean(d), st.stdev(d)
    se = sd / math.sqrt(len(d))
    return mean, se, (mean / se if se > 0 else float("inf")), len(d)


print(f"{'arm':4} {'description':32} {'val loss (mean)':>16} {'seeds':>5} {'params':>10} {'tok/s':>8} {'MoE load':>8}")
for arm, desc in NAMES.items():
    r = load(arm)
    if not r:
        continue
    vals = [x["final_val_loss"] for x in r.values()]
    tps = st.mean(x["tokens_per_sec"] for x in r.values())
    load_ = [x["moe_max_over_mean_load"] for x in r.values() if x.get("moe_max_over_mean_load")]
    print(f"{arm:4} {desc:32} {st.mean(vals):16.4f} {len(vals):5} {next(iter(r.values()))['n_params']:10,} "
          f"{tps:8.0f} {(f'{st.mean(load_):.2f}' if load_ else '-'):>8}")

print("\nPaired deltas (same seeds; negative = better; |t| >= 2.5 ~ the Lab's confirmation bar):")
for arm, ref in (("B", "A"), ("M", "A"), ("C", "A"), ("C", "B"), ("E", "C"), ("D", "C"), ("D", "A"), ("E", "A")):
    p = paired(arm, ref)
    if p:
        m, se, t, n = p
        print(f"  {arm} vs {ref}: {m:+.4f} ± {se:.4f}  t={t:+.2f}  (n={n})")

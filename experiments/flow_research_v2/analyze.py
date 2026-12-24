"""Leaderboard + paired t-tests for flow_research_v2 results.

usage: python analyze.py [--ref R5_BASE] [--md]
Arms are result names res_<ARM>_<seed>.json. Deltas are paired on the seeds both arms have.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_all(prefix=""):
    arms = defaultdict(dict)
    for p in sorted((HERE / "results").glob("res_*.json")):
        stem = p.stem[4:]
        arm, seed = stem.rsplit("_", 1)
        if not seed.isdigit():
            continue
        d = json.loads(p.read_text())
        if d.get("ok") and d.get("final"):
            arms[arm][int(seed)] = d
    return arms


def metric(d, key):
    f = d["final"]
    if key in ("r1", "r2", "r4", "r8"):
        return f["val_by_r"].get(key[1:])
    if key.startswith("ema"):
        return (f.get("ema") or {}).get(key[3:])
    if key.startswith("lawa"):
        return (f.get("lawa") or {}).get(key[4:])
    if key.startswith("s240r"):
        return d["step240"]["val_by_r"].get(key[5:])
    return d.get(key)


def paired(a, b, key):
    seeds = sorted(set(a) & set(b))
    ds = [metric(a[s], key) - metric(b[s], key) for s in seeds
          if metric(a[s], key) is not None and metric(b[s], key) is not None]
    n = len(ds)
    if n == 0:
        return None
    m = sum(ds) / n
    if n < 2:
        return m, float("nan"), float("nan"), n
    sd = math.sqrt(sum((x - m) ** 2 for x in ds) / (n - 1))
    se = sd / math.sqrt(n)
    return m, se, (m / se if se > 0 else float("inf")), n


def mean(arm, key):
    v = [metric(d, key) for d in arm.values() if metric(d, key) is not None]
    return sum(v) / len(v) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="R5_BASE")
    a = ap.parse_args()
    arms = load_all()
    ref = arms.get(a.ref, {})
    keys = ["r1", "r2", "r4", "r8"]
    print(f"| arm | seeds | r1 | r2 | r4 | r8 | EMA r4 | LAWA r4 | Δr2 (t) | Δr4 (t) | Δr8 (t) | load | drop | H_router | params | tok/s |")
    print("|" + "---|" * 16)
    rows = []
    for name, arm in arms.items():
        cells = []
        for k in ("r2", "r4", "r8"):
            p = paired(arm, ref, k) if name != a.ref else None
            if p is None:
                cells.append("—")
            else:
                m, se, t, n = p
                cells.append(f"{m:+.5f} ({t:+.2f}, n={n})" if n > 1 else f"{m:+.5f} (n=1)")
        d0 = next(iter(arm.values()))
        rows.append((mean(arm, "r4"), name, f"| {name} | {len(arm)} | " + " | ".join(f"{mean(arm, k):.5f}" for k in keys)
                     + f" | {mean(arm, 'ema4'):.5f} | {mean(arm, 'lawa4'):.5f} | " + " | ".join(cells)
                     + f" | {mean(arm, 'moe_load'):.3f} | {mean(arm, 'drop'):.4f} | {mean(arm, 'router_entropy'):.3f}"
                     + f" | {d0['infer_params']:,} | {mean(arm, 'train_tok_per_s'):.0f} |"))
    for _, _, row in sorted(rows):
        print(row)


if __name__ == "__main__":
    main()

"""Scaling-law figure for the runs: the Chinchilla law calibrated on Run 3, plus every run's val-loss curve.

Left panel: L(N, D) = E + A * N^-0.34 + B * D^-0.28 (Hoffmann et al. 2022). Only E is changed, shifted so
Run 3 sits on its curve. Run 4's loss then gives its dense-equivalent size, and the Run 5 projections follow
Run 4's curve to 15B and 30B tokens.
Right panel: val loss vs training tokens for every run, from W&B.

    WANDB_ENTITY=<you> python plot_scaling_law.py   # fetch the curves from W&B, cache them, draw
    python plot_scaling_law.py --offline  # draw from the cached results/scaling_curves.json

Writes results/scaling_law.png. When the restarted Run 5 exists, set RUN5_ID (and RUN5_FINAL when it finishes).
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "results" / "scaling_curves.json"
OUT = ROOT / "results" / "scaling_law.png"
PROJECT = "nanogpt"  # W&B project; the entity comes from the WANDB_ENTITY environment variable

# Run 5: the W&B run id to draw on the right panel. sfeo791t is the stopped aux-free (softmax) run;
# replace it with the restarted run's id.
RUN5_ID, RUN5_LABEL = "sfeo791t", "Run 5 (stopped at step 800)"
RUN5_FINAL = None  # Run 5's final val loss once it finishes (drawn as a filled point at RUN5_TOKENS)
RUN5_TOKENS = 15.0e9

# palette (reference categorical slots 1-3 + neutral context inks), light surface
SURF, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, CONTEXT, CONTEXT2 = "#257de0", "#f47230", "#00b894", "#b0b0b0", "#8a8a8a"
TOK_PER_STEP = 524_288

# run id: (colour, legend label, line width)
RUNS = {
    "f391ht63": (CONTEXT, "Run 1  GPT-2 blocks, 3 ep", 1.6),
    "rf1ahpe6": (CONTEXT2, "Run 2  LLaMA blocks, 3 ep", 1.6),
    "o88ir78y": (BLUE, "Run 3  LLaMA blocks, 1 ep (124M)", 2),
    "fhir8j0e": (ORANGE, "Run 4  MoE 8×2, 201M active", 2),
    RUN5_ID: (AQUA, RUN5_LABEL, 2),
}


def fetch_curves():
    """Read every run's (iter, eval/val_loss) history from W&B and cache it."""
    import wandb

    entity = os.environ.get("WANDB_ENTITY")
    if not entity:
        raise SystemExit("set WANDB_ENTITY to your W&B entity, or use --offline to draw from the cache")
    api = wandb.Api(timeout=120)
    out = {}
    for rid in RUNS:
        r = api.run(f"{entity}/{PROJECT}/{rid}")
        h = r.history(keys=["iter", "eval/val_loss"], samples=100_000, pandas=True)
        h = h.dropna().drop_duplicates("iter", keep="last").sort_values("iter")  # drops steps redone after a resume
        out[rid] = {"name": r.name, "iter": h["iter"].astype(int).tolist(), "val": h["eval/val_loss"].astype(float).tolist()}
        print(f"{rid} {r.name}: {len(h)} evals, last step {out[rid]['iter'][-1]}, val {out[rid]['val'][-1]:.4f}")
    CACHE.write_text(json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use the cached curves instead of W&B")
    args = ap.parse_args()
    curves = json.loads(CACHE.read_text()) if args.offline else fetch_curves()

    # Chinchilla (Hoffmann et al. 2022) parametric fit; E re-calibrated so Run 3 sits on its curve
    E0, A, B, a, b = 1.69, 406.4, 410.7, 0.34, 0.28
    L = lambda N, D, E: E + A / N**a + B / D**b
    N3, D3, L3 = 124.5e6, 7.44e9, 3.0462  # Run 3: params, tokens, final val loss
    E = E0 + (L3 - L(N3, D3, E0))
    N4a, D4, L4 = 201e6, 9.03e9, 2.8297  # Run 4: active params, tokens, final val loss
    Neq = (A / (L4 - E - B / D4**b)) ** (1 / a)  # dense size that gives Run 4's loss
    proj = {D: L4 - B / D4**b + B / D**b for D in (15e9, 30e9)}

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
    fig, (lp, rp) = plt.subplots(1, 2, figsize=(14, 6.2), facecolor=SURF, gridspec_kw={"wspace": 0.22})
    for ax in (lp, rp):
        ax.set_facecolor(SURF)
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xscale("log")

    # ---------------- left: the law
    D = np.logspace(np.log10(1e9), np.log10(4e10), 200)
    lines = [(N3, BLUE, "-", "124M dense (Runs 1–3)"),
             (N4a, ORANGE, (0, (4, 3)), "201M dense (= Run 4's active params)"),
             (Neq, ORANGE, "-", f"{Neq/1e6:.0f}M dense (= what Run 4 performs like)")]
    for N, c, ls, lab in lines:
        lp.plot(D, L(N, D, E), color=c, lw=2, ls=ls, label=lab)
    lp.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK, handlelength=2.6,
              title="model size on the law", title_fontsize=9)

    pts = [(D3, 3.0931, CONTEXT, "Run 1  3.093", (10, 2), "left"),
           (D3, 3.0548, CONTEXT2, "Run 2  3.055", (10, -2), "left"),
           (D3, L3, BLUE, "Run 3  3.046", (-10, -7), "right"),
           (D4, L4, ORANGE, "Run 4  2.830", (-10, 0), "right")]
    for x, y, c, lab, off, ha in pts:
        lp.scatter([x], [y], s=64, color=c, edgecolor=SURF, linewidth=2, zorder=5)
        lp.annotate(lab, (x, y), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=9, color=INK)
    for x, y in proj.items():
        lp.scatter([x], [y], s=70, facecolor=SURF, edgecolor=AQUA, linewidth=2.2, zorder=6)
        lp.annotate(f"{x/1e9:.0f}B tokens: {y:.2f}", (x, y), xytext=(0, -16), textcoords="offset points",
                    ha="center", va="top", fontsize=9, color=INK)
    if RUN5_FINAL is not None:
        lp.scatter([RUN5_TOKENS], [RUN5_FINAL], s=64, color=AQUA, edgecolor=SURF, linewidth=2, zorder=7)
        lp.annotate(f"Run 5  {RUN5_FINAL:.3f}", (RUN5_TOKENS, RUN5_FINAL), xytext=(-10, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=9, color=INK)
    lp.set(xlim=(1e9, 4e10), ylim=(2.5, 3.6), xlabel="training tokens (log scale)", ylabel="final validation loss")
    lp.set_title("Chinchilla law, calibrated to your data", loc="left", fontsize=12, color=INK, pad=30)
    lp.text(0, 1.02, "L(N, D) = E + A·N$^{-0.34}$ + B·D$^{-0.28}$ (Hoffmann et al. 2022); E shifted so Run 3 sits on its curve.\n"
            "Hollow = Run 5 if it only matched Run 4's recipe (15B = the plan, 30B = if extended).",
            transform=lp.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    lp.set_xticks([1e9, 2e9, 5e9, 1e10, 2e10, 4e10], ["1B", "2B", "5B", "10B", "20B", "40B"])
    lp.minorticks_off()

    # ---------------- right: the actual curves
    for rid, (c, lab, lw) in RUNS.items():
        h = curves[rid]
        rp.plot(np.array(h["iter"]) * TOK_PER_STEP, h["val"], color=c, lw=lw, label=f"{lab}  ({h['val'][-1]:.3f})")
    rp.set(xlim=(4e7, 1.2e10), ylim=(2.7, 5.0), xlabel="training tokens (log scale)", ylabel="validation loss")
    rp.set_title("Your runs, val loss during training", loc="left", fontsize=12, color=INK, pad=30)
    rp.text(0, 1.02, "Same val.bin and the same first 1,280 sequences in every run. Each step = 524,288 tokens.",
            transform=rp.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    rp.set_xticks([1e8, 3e8, 1e9, 3e9, 1e10], ["100M", "300M", "1B", "3B", "10B"])
    rp.minorticks_off()
    rp.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK, handlelength=2.2)

    fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor=SURF)
    print(f"E={E:.4f}  Run 4 dense-equivalent {Neq/1e6:.0f}M  projections "
          f"{ {f'{k/1e9:.0f}B': round(v, 3) for k, v in proj.items()} }  -> {OUT}")


if __name__ == "__main__":
    main()

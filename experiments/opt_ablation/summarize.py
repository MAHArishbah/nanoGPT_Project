"""Summarise the optimizer-ablation logs: per run, per arm (mean +- std over seeds) and paired
GGN-minus-Muon differences (same seed = same init, data order and r sequence).

$ python experiments/opt_ablation/summarize.py LOG_DIR [--out LOG_DIR/summary.txt]
"""

import argparse
import re
import statistics as st
from pathlib import Path

ARMS = ["GGN_B85", "MUON_B85", "MUON_B95"]
EVAL_RE = re.compile(r"^step (\d+) (?:eval|done|paused): train loss ([\d.]+), val loss ([\d.]+)")
STEP_RE = re.compile(
    r"\| step (\d+) \| loss ([\d.]+) .*?\| dt ([\d.]+)ms .*?\| lb ([\d.]+) \| drop ([\d.]+)% \| drop max ([\d.]+)%"
)


def parse(path: Path) -> dict:
    vals, steps = {}, []
    warn = errors = hooks_ok = hooks_lines = 0
    for line in path.read_text(errors="ignore").splitlines():
        if m := EVAL_RE.match(line):
            vals[int(m[1])] = float(m[3])
        elif m := STEP_RE.search(line):
            steps.append((int(m[1]), float(m[3]), float(m[4]), float(m[5]), float(m[6])))
        elif line.startswith("[ggn hooks]"):
            hooks_lines += 1
            warn += "WARNING" in line
            hooks_ok += bool(re.search(r"A stats (\d+)/\1 params .*B stats (\d+)/\2 params", line))
        elif "Traceback" in line or "Error" in line:
            errors += 1
    late = [s for s in steps if s[0] >= 200]
    timed = [s[1] for s in steps if s[0] >= 50]
    return {
        "vals": vals,
        "final": vals[max(vals)] if vals else None,
        "last_step": max(vals) if vals else None,
        "dt_med": st.median(timed) if timed else None,
        "lb_mean": st.mean(s[2] for s in late) if late else None,
        "drop_mean": st.mean(s[3] for s in late) if late else None,
        "dropmax_max": max(s[4] for s in late) if late else None,
        "hooks": f"{hooks_ok}/{hooks_lines} full" + (f", {warn} WARN" if warn else "") if hooks_lines else "-",
        "errors": errors,
    }


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    return f"{st.mean(xs):.4f} +- {st.stdev(xs):.4f} (n={len(xs)})" if len(xs) > 1 else f"{xs[0]:.4f} (n=1)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    d = Path(a.log_dir)
    runs = {}
    for p in sorted(d.glob("*_s*.log")):
        arm, seed = p.stem.rsplit("_s", 1)
        runs[(arm, seed)] = parse(p)
    seeds = sorted({s for _, s in runs})
    lines = []
    w = lines.append

    w("== per run (drop/lb from step 200 on; dt median from step 50 on)")
    w(f"{'run':<18}{'last':>6}{'final val':>11}{'v500':>9}{'v1000':>9}{'v1500':>9}{'dt ms':>9}"
      f"{'lb':>7}{'drop%':>7}{'dmax%':>7}  hooks / errors")
    for (arm, seed), r in sorted(runs.items()):
        v = r["vals"]
        f = lambda x, p=4: f"{x:.{p}f}" if x is not None else "-"
        w(f"{arm + '_s' + seed:<18}{str(r['last_step']):>6}{f(r['final']):>11}{f(v.get(500)):>9}{f(v.get(1000)):>9}"
          f"{f(v.get(1500)):>9}{f(r['dt_med'], 0):>9}{f(r['lb_mean'], 3):>7}{f(r['drop_mean'], 2):>7}"
          f"{f(r['dropmax_max'], 1):>7}  {r['hooks']} / {r['errors']}")

    w("\n== per arm: final val loss over seeds (only runs that reached step 2000)")
    full = {k: r for k, r in runs.items() if r["last_step"] == 2000}
    for arm in ARMS:
        w(f"{arm:<10} final {ms([full[(arm, s)]['final'] for s in seeds if (arm, s) in full])}"
          f" | v1000 {ms([runs[(arm, s)]['vals'].get(1000) for s in seeds if (arm, s) in runs])}")

    w("\n== paired differences, final val (negative = GGN better)")
    for base in ["MUON_B85", "MUON_B95"]:
        diffs = [full[("GGN_B85", s)]["final"] - full[(base, s)]["final"]
                 for s in seeds if ("GGN_B85", s) in full and (base, s) in full]
        per = ", ".join(f"{x:+.4f}" for x in diffs)
        w(f"GGN_B85 - {base:<9}: {ms(diffs)}   per seed [{per}]")
    diffs = [full[("MUON_B85", s)]["final"] - full[("MUON_B95", s)]["final"]
             for s in seeds if ("MUON_B85", s) in full and ("MUON_B95", s) in full]
    w(f"MUON_B85 - MUON_B95 : {ms(diffs)}   (momentum effect alone)")

    text = "\n".join(lines)
    print(text)
    out = Path(a.out) if a.out else d / "summary.txt"
    out.write_text(text + "\n")


if __name__ == "__main__":
    main()

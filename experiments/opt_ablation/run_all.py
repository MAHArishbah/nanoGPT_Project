"""Run the optimizer-ablation arms one after another (running them in parallel ran the 16 GB laptop
out of memory). Each arm writes experiments/opt_ablation/<ARM>.log / .err.

$ python experiments/opt_ablation/run_all.py [--steps 2000] [--threads 6] [--arms GGN_B85,MUON_B85,MUON_B95]
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--arms", default="GGN_B85,MUON_B85,MUON_B95")
a = ap.parse_args()

for arm in a.arms.split(","):
    with open(HERE / f"{arm}.log", "w") as out, open(HERE / f"{arm}.err", "w") as err:
        rc = subprocess.call(
            [sys.executable, "-u", str(HERE / "run_opt_arm.py"), arm,
             "--steps", str(a.steps), "--threads", str(a.threads)],
            cwd=ROOT, stdout=out, stderr=err,
        )
    with open(HERE / "run_all.status", "a") as s:
        s.write(f"{arm} exit {rc}\n")

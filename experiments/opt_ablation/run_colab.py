"""Colab driver for the optimizer ablation: arms x seeds on one GPU, up to --parallel runs at a time
(the small proxy model leaves the GPU mostly idle, so several runs share it; per-run step times are
then not comparable, which is fine: speed comes from the full-size benchmark).

Logs go to --log-dir (put it on Drive so nothing is lost if the runtime dies); checkpoints go to
--out-root on local disk. Each finished run appends "<ARM>_s<SEED> exit <code> <minutes> min"
to <log-dir>/status.txt.

$ python experiments/opt_ablation/run_colab.py --log-dir /content/drive/MyDrive/opt_ablation/logs \
      [--steps 2000] [--seeds 1337,1338,1339] [--arms GGN_B85,MUON_B85,MUON_B95] [--ggn-tap 10] \
      [--parallel 3] [--skip-done]
"""

import argparse
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--log-dir", required=True)
ap.add_argument("--out-root", default="/content/opt_out")
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--seeds", default="1337")
ap.add_argument("--arms", default="GGN_B85,MUON_B85,MUON_B95")
ap.add_argument("--ggn-tap", type=int, default=10)  # GGN stats every N steps (benchmark tap_freq)
ap.add_argument("--parallel", type=int, default=1)  # runs at the same time on the one GPU
ap.add_argument("--skip-done", action="store_true")  # skip runs status.txt already lists with exit 0
a = ap.parse_args()

log_dir = Path(a.log_dir)
log_dir.mkdir(parents=True, exist_ok=True)
status = log_dir / "status.txt"
done = set()
if a.skip_done and status.exists():
    done = {ln.split()[0] for ln in status.read_text().splitlines() if " exit 0 " in ln}

jobs = []  # seed-major, so each seed's arms run side by side
for seed in a.seeds.split(","):
    for arm in a.arms.split(","):
        name = f"{arm}_s{seed}"
        if name in done:
            print(f"{name}: already done, skipped", flush=True)
        else:
            jobs.append((arm, seed, name))

threads = 2 if a.parallel <= 1 else 1  # CPU threads per run (the runs are launch-bound, not CPU math)
lock = threading.Lock()


def run(job):
    arm, seed, name = job
    t0 = time.time()
    with open(log_dir / f"{name}.log", "w") as out:
        rc = subprocess.call(
            [sys.executable, "-u", str(HERE / "run_opt_arm.py"), arm,
             "--steps", str(a.steps), "--device", "cuda", "--seed", seed, "--threads", str(threads),
             "--dtype", "bfloat16", "--compile",  # production Run 5 conditions
             "--ggn-tap", str(a.ggn_tap),  # used by the GGN arm only
             "--out-dir", str(Path(a.out_root) / name)],
            cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
        )
    mins = (time.time() - t0) / 60
    with lock:
        with open(status, "a") as s:
            s.write(f"{name} exit {rc} {mins:.1f} min\n")
        print(f"{name}: exit {rc}, {mins:.1f} min", flush=True)
    return rc


print(f"{len(jobs)} runs, {a.parallel} at a time, tap {a.ggn_tap}", flush=True)
with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as pool:
    codes = list(pool.map(run, jobs))
print(f"all done: {sum(c == 0 for c in codes)}/{len(codes)} exit 0", flush=True)

"""Tiny job queue: keeps r5h.py runs going from queue.txt (lines 'NAME | args...').

Results -> results/res_NAME.json, logs -> logs/NAME.log. A job is skipped when its result OR its log exists
(so a restarted queue never relaunches a run that is still going). Capacity is a RAM budget: a Shakespeare
run weighs 1.0, a --fineweb run 1.5; the budget is argv[1] (default 3) and can be changed live by writing a
number to the file BUDGET. Running jobs are counted from the process table (pgrep), so jobs started by an
earlier queue process count too. Polls every 20 s; touch STOP to stop launching and exit.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
(HERE / "results").mkdir(exist_ok=True)
(HERE / "logs").mkdir(exist_ok=True)


def budget():
    f = HERE / "BUDGET"
    try:
        return float(f.read_text().strip())
    except (OSError, ValueError):
        return float(sys.argv[1]) if len(sys.argv) > 1 else 3.0


def running_weight():
    out = subprocess.run(["pgrep", "-af", ".py --out /mnt"], capture_output=True, text=True).stdout
    w = 0.0
    for line in out.splitlines():
        if "pgrep" in line:
            continue
        w += (2.0 if "bd.py" in line else 1.5) if "--fineweb" in line else 1.0
    return w


def weight(args):
    if "--fineweb" in args:
        return 2.0 if "--bd" in args else 1.5
    return 1.0


procs = []
while True:
    procs = [p for p in procs if p.poll() is None]
    if (HERE / "STOP").exists():
        print("STOP", flush=True)
        break
    try:
        lines = [l.strip() for l in (HERE / "queue.txt").read_text().splitlines()
                 if l.strip() and not l.strip().startswith("#")]
    except OSError as ex:  # /mnt/e can return EIO while the file is being rewritten from Windows
        print("queue read failed:", ex, flush=True)
        time.sleep(20)
        continue
    for l in lines:
        name, args = [s.strip() for s in l.split("|", 1)]
        if (HERE / f"results/res_{name}.json").exists() or (HERE / f"logs/{name}.log").exists():
            continue
        if running_weight() + weight(args) > budget() + 1e-9:
            break  # keep queue order: wait for room
        flags = {"--bd": "bd.py", "--mdlm": "mdlm.py", "--mar": "mar.py"}
        script = next((v for k, v in flags.items() if k in args.split()), "r5h.py")
        cmd = [PY, "-I", str(HERE / script), "--out", str(HERE / f"results/res_{name}.json")] + \
            [x for x in args.split() if x not in flags]
        log = open(HERE / f"logs/{name}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE,
                                      start_new_session=True))
        print(time.strftime("%H:%M:%S"), "start", name, args, flush=True)
        time.sleep(2)
    time.sleep(20)

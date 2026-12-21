"""Live status of the run6 ablation (read-only). Run in WSL:  watch -n 30 python3 status6.py"""
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent / "results"
ORDER = ["D", "D5", "D7", "G", "R1", "R3", "Lcat", "Ladd", "L5cat", "L5add", "D10"]
SEEDS = (1337, 1338, 1339)

running = {}  # (arm, seed) -> elapsed
ps = subprocess.run(["ps", "-eo", "etime,args"], capture_output=True, text=True).stdout
for line in ps.splitlines():
    m = re.search(r"^\s*(\S+)\s.*run6_ablation\.py.*--seed (\d+) --out results/res_(\w+?)_\d+\.json\.tmp", line)
    if m:
        running[(m.group(3), int(m.group(2)))] = m.group(1)
waiting = sum("run6_combined.sh" in l for l in ps.splitlines())

done = 0
print(f"{'arm':6}" + "".join(f"{s:>22}" for s in SEEDS))
for arm in ORDER:
    cells = []
    for s in SEEDS:
        f = HERE / f"res_{arm}_{s}.json"
        if f.exists():
            r = json.loads(f.read_text())
            cells.append(f"done {r['final_val_loss']:.4f} ({r['wall_s']/60:.0f}m)")
            done += 1
        elif (arm, s) in running:
            cells.append(f"RUNNING {running[(arm, s)]}")
        else:
            cells.append("-")
    print(f"{arm:6}" + "".join(f"{c:>22}" for c in cells))
print(f"\n{done}/{len(ORDER) * len(SEEDS)} runs done; {len(running)} running"
      + (f"; combined arms queued ({waiting} waiting scripts)" if waiting else ""))

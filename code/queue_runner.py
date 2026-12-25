"""Run fl2.py tasks with N workers; a branch task waits until its seed's prefix exists. Tasks are claimed with O_EXCL lock files."""
import os, sys, subprocess, time
ds, seeds, out = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3]
BR = ["none", "shift", "targeted", "night", "falsepos", "backdoor"]
tasks = []
for s in seeds: tasks.append((s, "prefix"))
for s in seeds: tasks += [(s, b) for b in BR]
os.makedirs(os.path.join(out, "locks"), exist_ok=True); os.makedirs(os.path.join(out, "logs"), exist_ok=True)
def done(s, t):
    return os.path.exists(os.path.join(out, f"{ds}_s{s}_prefix.pkl" if t == "prefix" else f"{ds}_s{s}_{t}_history.json"))
while True:
    pending = [(s, t) for s, t in tasks if not done(s, t)]
    if not pending: break
    claimed = None
    for s, t in pending:
        if t != "prefix" and not done(s, "prefix"): continue
        lk = os.path.join(out, "locks", f"{ds}_s{s}_{t}.lock")
        try:
            os.close(os.open(lk, os.O_CREAT | os.O_EXCL)); claimed = (s, t); break
        except FileExistsError:
            continue
    if claimed is None:
        if all(os.path.exists(os.path.join(out, "locks", f"{ds}_s{s}_{t}.lock")) for s, t in pending): break
        time.sleep(20); continue
    s, t = claimed
    with open(os.path.join(out, "logs", f"{ds}_s{s}_{t}.log"), "w") as lf:
        subprocess.run([sys.executable, "code/fl2.py", "--ds", ds, "--seed", str(s), "--task", t, "--out", out, "--threads", "1"],
                       stdout=lf, stderr=subprocess.STDOUT)

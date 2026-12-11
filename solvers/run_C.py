import json, sys, os, time
sys.path.insert(0, os.getcwd())
N = int(sys.argv[1]); RUNS_TO_RUN = sys.argv[2].split(",")
nb = json.load(open("bc-train.ipynb", encoding="utf-8"))
cells = {c["id"]: "".join(c["source"]) for c in nb["cells"]}
g = {"__name__": "__ab__"}
for cid in ["imports01", "simpath02", "a4fd518e", "bctrain06", "infergru08", "teacherfix12"]:
    exec(compile(cells[cid], cid, "exec"), g)
for run in RUNS_TO_RUN:
    src = cells["direct16"].replace('RUN = "A"', f'RUN = "{run}"').replace("EPOCHS_DIRECT = 60000", f"EPOCHS_DIRECT = {N}")
    t0 = time.time(); exec(compile(src, f"direct16_{run}", "exec"), g); print(f"[direct16 {run}] {time.time()-t0:.0f}s", flush=True)
    src = cells["cmp18"]
    exec(compile(src.replace("RUN", "RUN"), f"cmp18_{run}", "exec"), dict(g, RUN=run)) if False else None
    g["RUN"] = run
    exec(compile(cells["cmp18"], f"cmp18_{run}", "exec"), g); print(f"[cmp18 {run}] done", flush=True)
print("ALL_RUNS_DONE", flush=True)

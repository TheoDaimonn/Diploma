"""Прогон учителя как в статье: пример 1, случай A, z = (r, p), d = 27, Bmax = 1000, M = 15, R = 8e-5.

    python run_paper.py worker W N_WORKERS   — проходы W, W + N_WORKERS, ...; уже сделанные пропускаются
    python run_paper.py recover              — восстановление модели 184.57 из прогона на центрах подобластей
    python run_paper.py report               — сводка по сделанным проходам

Проходы независимы (шаг 10 статьи возвращает к шагу 2), поэтому считаются параллельно.
Smax = 1, L = 2000, r_init = 5 — допущения, в статье значения не приведены.
"""
import glob
import json
import pathlib
import sys
import time

import numpy as np

import mamrs_teacher as mt

OUT = pathlib.Path(__file__).resolve().parent / "paper_run"
BMAX = 1000
I_STAR_PAPER_GRID = 164.90159461939166   # разомкнутый оптимум на сетке start_grid(), L-BFGS-B, 3 перезапуска


def worker(w, n):
    log = OUT / f"w{w}.jsonl"
    done = {json.loads(l)["seed"]: json.loads(l)["J"] for l in log.read_text().splitlines()} if log.exists() else {}
    best = min(done.values(), default=np.inf)
    for seed in range(w, BMAX, n):
        if seed in done:
            continue
        t0 = time.time()
        m = mt.train(mode="incomplete", meas=("r", "p"), d=27, seed=seed, Bmax=1, Smax=1,
                     M=15, R=8e-5, L=2000, r_init=5)
        if m["J_full"] < best:
            best = m["J_full"]
            mt.save_model(m, OUT / f"best_w{w}.npz")
        with open(log, "a") as f:
            f.write(json.dumps({"seed": seed, "J": m["J_full"], "t": time.time() - t0}) + "\n")


def recover():
    """До исправления шага 7 шаг сжимался после M-1 неудач, поэтому здесь M = 14; t0 = 2 — старое значение."""
    X = mt.start_grid(centers=True)
    for i in range(12):
        m = mt.train(mode="incomplete", meas=("r", "p"), d=27, seed=400000 + i, Bmax=1, Smax=1,
                     M=14, R=8e-5, L=2000, r_init=5, X_train=X, t0=2.0)
        print("seed", 400000 + i, "J", m["J_full"], flush=True)
        if abs(m["J_full"] - 184.57358301601525) < 1e-3:
            mt.save_model(m, OUT.parent / "teacher_centers_184.npz")
            print("RECOVERED", flush=True)
            return
    print("NOT_RECOVERED", flush=True)


def report():
    J = np.array([json.loads(l)["J"] for p in glob.glob(str(OUT / "w*.jsonl"))
                  for l in open(p).read().splitlines()])
    m = min((mt.load_model(p) for p in glob.glob(str(OUT / "best_w*.npz"))), key=lambda x: x["J_full"])
    X_unseen = mt.make_point_sets(n_total=10000, n_meta=500, seed=0)[1]
    res = dict(passes=len(J), J_best=float(J.min()), J_median=float(np.median(J)), J_mean=float(J.mean()),
               J_std=float(J.std()), I_grid=mt.evaluate(m)[0], I_unseen=mt.evaluate(m, X=X_unseen)[0],
               I_star_grid=I_STAR_PAPER_GRID, I_paper=167.1622, I_zero_grid=mt.zero_control_cost())
    print(json.dumps(res, indent=1))
    with open(OUT / "report.json", "w") as f:
        json.dump(res, f, indent=1)
    mt.save_model(m, OUT.parent / "teacher_paper_A.npz")


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "recover":
        recover()
    else:
        report()

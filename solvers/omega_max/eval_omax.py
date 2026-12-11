"""Оценка регулятора Ω_max на отложенной тестовой выборке (test_set.npz) против эталона I*.

python eval_omax.py run1 [ckpt|best] [refine]
  ckpt   — текущие веса из run1/ckpt.pt (лучшая на данный момент эпоха), best — итоговые run1/best.pt;
  refine — дополнительно пересчитать I* с теплым стартом от управлений ученика (берется минимум).
Пишет run1/test_report.json и run1/test_report.png.
"""
import json, pathlib, sys
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import train_omax as T

HERE = pathlib.Path(__file__).resolve().parent


def load_model(run_dir, which):
    run_dir = HERE / run_dir
    m = T.SymGRU()
    if which == "best":
        d = torch.load(run_dir / "best.pt", weights_only=False)
        m.load_state_dict(d["model"]); epoch = d["config"]["best_epoch"]
    else:
        d = torch.load(run_dir / "ckpt.pt", weights_only=False)
        m.load_state_dict(d["best"]["state"]); epoch = d["best"]["epoch"]
    m.eval()
    return m, epoch


def main(run, which="ckpt", refine=False):
    m, epoch = load_model(run, which)
    test = np.load(HERE / "test_set.npz", allow_pickle=True)
    X, group, I_star = test["X"], test["group"], test["I_star"].copy()
    for f in sorted(HERE.glob("run*/I_star_refined.npy")):   # самый сильный эталон из всех пересчетов
        I_star = np.minimum(I_star, np.load(f))
    for f in sorted(HERE.glob("I_star_pmp_*.npy")):          # глобальный поиск PMP (только тест); nan — еще не посчитано
        I_star = np.fmin(I_star, np.load(f))
    with torch.no_grad():
        I, _, U = T.rollout(m, torch.tensor(X), keep=True)
    I, U = I.numpy(), U.numpy()
    if refine:
        import make_test
        for i in range(len(X)):
            f, _ = make_test.solve(X[i], extra_starts=[U[i]])
            I_star[i] = min(I_star[i], f) if np.isfinite(I_star[i]) else f
        np.save(HERE / run / "I_star_refined.npy", I_star)
    ok = np.isfinite(I_star)
    ratio = I / I_star
    size = np.abs(X / T.BOX).max(1)                      # доля размера бокса, L∞
    report = dict(epoch=epoch, n=int(ok.sum()), scale=m.scale().tolist(), groups={}, shells=[])
    for gname in ["omega", "hbox", "logradius", "uniform"]:
        k = ok & (group == gname)
        report["groups"][gname] = dict(n=int(k.sum()), I=float(I[k].mean()), I_star=float(I_star[k].mean()),
                                       gap_pct=float(100 * (I[k].mean() / I_star[k].mean() - 1)),
                                       median_ratio=float(np.median(ratio[k])),
                                       frac_gt_5pct=float(np.mean(ratio[k] > 1.05)), frac_gt_2x=float(np.mean(ratio[k] > 2)),
                                       frac_below_star=float(np.mean(ratio[k] < 1 - 1e-6)))
    edges = [0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0001]
    for a, b in zip(edges[:-1], edges[1:]):
        k = ok & (size >= a) & (size < b)
        if k.sum():
            report["shells"].append(dict(lo=a, hi=min(b, 1.0), n=int(k.sum()), median_ratio=float(np.median(ratio[k])),
                                         frac_gt_5pct=float(np.mean(ratio[k] > 1.05)), frac_gt_2x=float(np.mean(ratio[k] > 2))))
    json.dump(report, open(HERE / run / "test_report.json", "w"), ensure_ascii=False, indent=1)

    INK, MUTED, GRID = "#1a1a19", "#6b6a64", "#e4e2dc"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cols = {"omega": "#eb6834", "hbox": "#eda100", "logradius": "#2a78d6", "uniform": "#1baf7a"}
    names = {"omega": "Ω из статьи", "hbox": "бокс H", "logradius": "лог. по радиусу", "uniform": "равномерно по Ω_train"}
    for gname, col in cols.items():
        k = ok & (group == gname)
        ax.scatter(size[k], ratio[k], s=10, color=col, alpha=0.7, label=names[gname], edgecolors="none")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.axhline(1, color=MUTED, lw=0.8); ax.axhline(1.05, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("размер старта: max(|p|/166, |q|/530, |r|/530)"); ax.set_ylabel("I / I*")
    ax.set_title(f"Отложенный тест на Ω_train (эпоха {epoch})", loc="left", color=INK)
    ax.grid(color=GRID, lw=0.6); ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(HERE / run / "test_report.png", dpi=150)

    print(f"эпоха {epoch}, масштаб {[round(s) for s in report['scale']]}")
    for gname, r in report["groups"].items():
        print(f"  {gname:10s} n={r['n']:4d}  I={r['I']:10.1f}  I*={r['I_star']:10.1f}  разрыв {r['gap_pct']:+8.2f}%  "
              f"медиана I/I* {r['median_ratio']:.4f}  >5%: {100 * r['frac_gt_5pct']:.0f}%  >2x: {100 * r['frac_gt_2x']:.0f}%  "
              f"ниже I*: {100 * r['frac_below_star']:.0f}%")
    for s in report["shells"]:
        print(f"  размер {s['lo']:.2f}-{s['hi']:.2f}: n={s['n']:4d}  медиана I/I* {s['median_ratio']:.4f}  "
              f">5%: {100 * s['frac_gt_5pct']:.0f}%  >2x: {100 * s['frac_gt_2x']:.0f}%")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run1", sys.argv[2] if len(sys.argv) > 2 else "ckpt",
         len(sys.argv) > 3 and sys.argv[3] == "refine")

"""Глобальный поиск эталона I* через принцип максимума Понтрягина (PMP).

Любое оптимальное управление — экстремаль PMP, а экстремаль задается тремя числами — начальными значениями
сопряженных переменных. В масштабированных переменных mu = (lambda_p / 6, lambda_q, 0.2 lambda_r):
    u_j = -U_MAX * sign(mu_j)  при |mu_j| > 1,  u_j = 0  при |mu_j| < 1   (особые участки |mu_j| = 1 —
    через сглаженное правило u_j = -U_MAX * sign(mu_j) * clip((|mu_j| - 1) / eps, 0, 1)),
    mu1' = (0.2 / 6) (r mu2 - 5 q mu3),   mu2' = -p mu3,   mu3' = 0.04 p mu2.
Алгоритм для точки x0:
  1) плотная сетка mu(0) в [-3, 3]^3 при нескольких eps — пачкой считаем стоимость на дискретной модели (RK4, 100 шагов);
  2) лучшие узлы уточняем Нелдером — Мидом по mu(0);
  3) управления лучших экстремалей доводим точным прямым решателем (L-BFGS-B, u = u+ - u-) на той же модели;
  4) результат = минимум по всем кандидатам и по уже известному эталону.
"""
import pathlib, sys, time
import numpy as np, torch
from scipy.optimize import minimize
import train_omax as T
import make_test as MT

torch.set_default_dtype(torch.float64)
HERE = pathlib.Path(__file__).resolve().parent
U, N, H, W = T.U_MAX, T.N_STEPS, T.H, T.TERM_W
GRID = np.linspace(-3.0, 3.0, 19)
MU_GRID = torch.tensor(np.stack(np.meshgrid(GRID, GRID, GRID, indexing="ij"), -1).reshape(-1, 3))
EPS_LIST = (0.02, 0.3)


def mu_dot(x, mu):
    p, q, r = x[:, 0], x[:, 1], x[:, 2]
    return torch.stack([(0.2 / 6) * (r * mu[:, 1] - 5 * q * mu[:, 2]), -p * mu[:, 2], 0.04 * p * mu[:, 1]], 1)


def extremal(x0, mu0, eps):
    """Пачка экстремалей: x0 (3,), mu0 (K, 3) -> стоимость на дискретной модели (K,), управления (K, N, 3)."""
    K = mu0.shape[0]
    x = torch.tensor(x0).repeat(K, 1); mu = mu0.clone()
    cost = torch.zeros(K); us = []
    for _ in range(N):
        a = torch.clamp((mu.abs() - 1) / eps, 0, 1)
        u = -U * torch.sign(mu) * a
        # совместный RK4 для (x, mu) при постоянном на шаге u; часть x совпадает с моделью среды
        k1x, k1m = T.sat_rhs(x, u), mu_dot(x, mu)
        x2, m2 = x + H / 2 * k1x, mu + H / 2 * k1m
        k2x, k2m = T.sat_rhs(x2, u), mu_dot(x2, m2)
        x3, m3 = x + H / 2 * k2x, mu + H / 2 * k2m
        k3x, k3m = T.sat_rhs(x3, u), mu_dot(x3, m3)
        x4, m4 = x + H * k3x, mu + H * k3m
        k4x, k4m = T.sat_rhs(x4, u), mu_dot(x4, m4)
        x = x + H / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        mu = mu + H / 6 * (k1m + 2 * k2m + 2 * k3m + k4m)
        cost = cost + u.abs().sum(1) * H
        us.append(u)
    return cost + W * (x * x).sum(1), torch.stack(us, 1)


def polish(x0, U0):
    """Точный прямой решатель (тот же, что для эталона) из стартового управления U0 (N, 3)."""
    import jax.numpy as jnp
    x0j = jnp.asarray(x0, dtype=jnp.float64)
    def fun(v):
        f, g = MT.fg(jnp.asarray(v), x0j)
        return float(f), np.asarray(g, dtype=float)
    v0 = np.concatenate([np.maximum(U0, 0).ravel(), np.maximum(-U0, 0).ravel()])
    r = minimize(fun, v0, jac=True, method="L-BFGS-B", bounds=MT.BOUNDS,
                 options={"maxiter": 8000, "maxfun": 30000, "ftol": 1e-15, "gtol": 1e-9, "maxcor": 30})
    return float(r.fun)


def global_ref(x0, top=4, nm_iter=300):
    cands = []
    with torch.no_grad():
        for eps in EPS_LIST:
            c, Us = extremal(x0, MU_GRID, eps)
            for i in torch.argsort(c)[:top].tolist():
                cands.append((float(c[i]), eps, MU_GRID[i].numpy(), Us[i].numpy()))
        cands.sort(key=lambda z: z[0])
        refined = []
        for c0, eps, m0, U0 in cands[:top]:                       # Нелдер — Мид по mu(0)
            f = lambda m: float(extremal(x0, torch.tensor(m)[None], eps)[0])
            r = minimize(f, m0, method="Nelder-Mead", options={"maxiter": nm_iter, "xatol": 1e-4, "fatol": 1e-6})
            Ur = extremal(x0, torch.tensor(r.x)[None], eps)[1][0].numpy()
            refined.append((float(r.fun), Ur))
    best_ext = min(z[0] for z in refined)
    best = min(polish(x0, Ur) for _, Ur in refined)
    return best, best_ext


if __name__ == "__main__":
    n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    out = HERE / (sys.argv[2] if len(sys.argv) > 2 else "I_star_pmp_probe.npy")
    test = np.load(HERE / "test_set.npz", allow_pickle=True)
    X, group = test["X"], test["group"]
    I_old = np.minimum(test["I_star"], *[np.load(f) for f in sorted(HERE.glob("run*/I_star_refined.npy"))])
    lb_all = 6 * np.abs(X[:, 0]) + np.hypot(X[:, 1], X[:, 2]) - 0.01
    if n_per > 0:
        idx = np.concatenate([np.where(group == g)[0][:n_per] for g in ["omega", "hbox", "logradius", "uniform"]])
    else:   # все тестовые точки, где оптимум еще не доказан (эталон выше нижней оценки более чем на 0.1%)
        idx = np.where(I_old / lb_all > 1.001)[0]
        print(f"точек без доказанного оптимума: {len(idx)} из {len(X)}", flush=True)
    I_new = np.full(len(X), np.nan)
    if out.exists():
        I_new = np.load(out)
    t0 = time.time()
    for n, i in enumerate(idx):
        if np.isfinite(I_new[i]):
            continue
        val, _ = global_ref(X[i])
        I_new[i] = min(val, I_old[i])
        if (n + 1) % 10 == 0 or n + 1 == len(idx):
            np.save(out, I_new)
            print(f"{n + 1}/{len(idx)} за {time.time() - t0:.0f} с", flush=True)
    np.save(out, I_new)
    lb = 6 * np.abs(X[:, 0]) + np.hypot(X[:, 1], X[:, 2]) - 0.01
    for g in ["omega", "hbox", "logradius", "uniform"]:
        k = np.intersect1d(idx, np.where(group == g)[0])
        k = k[np.isfinite(I_new[k])]
        if len(k) == 0:
            continue
        impr = (I_old[k] - I_new[k]) / I_old[k]
        print(f"{g:10s} n={len(k):4d}  улучшение эталона: среднее {100 * impr.mean():.2f}%, макс {100 * impr.max():.2f}%, "
              f"улучшено точек {100 * np.mean(impr > 1e-4):.0f}% | I*/оценка снизу: медиана {np.median(I_new[k] / lb[k]):.4f}, "
              f"макс {np.max(I_new[k] / lb[k]):.3f}")

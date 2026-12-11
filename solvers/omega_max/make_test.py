"""Тестовая выборка на Ω_train = [-166,166] x [-530,530]^2 и эталон I* (оптимум с полной информацией).

I* — разомкнутое оптимальное управление: u = u+ - u-, u± in [0, U_MAX], |u| = u+ + u- (гладко),
L-BFGS-B, несколько стартов (ноль, гашение p постоянным u1, случайные), берется лучший.
Результат пишется в test_set.npz по мере счета (можно прервать и продолжить).
"""
import importlib.util, pathlib, sys, time
import numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("env1", HERE.parents[1] / "envs" / "first-env.py")
env1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(env1)
jax.config.update("jax_enable_x64", True)
N, H, U, W = 100, env1.T_END / 100, env1.U_MAX, env1.TERM_W
BOX = np.array([166.0, 530.0, 530.0])
OUT = HERE / "test_set.npz"


def make_points():
    rng = np.random.default_rng(2024)
    uni = rng.uniform(-BOX, BOX, size=(400, 3))
    lam = np.exp(rng.uniform(np.log(0.01), 0.0, size=(400, 1)))
    logr = rng.uniform(-BOX, BOX, size=(400, 3)) * lam
    X_unseen_idx = np.arange(200)                       # первые 200 точек X_unseen (исходная Ω)
    hbox = rng.uniform([20.0, 10.0, 10.0], [28.0, 18.0, 18.0], size=(200, 3))
    return uni, logr, hbox, X_unseen_idx


def I_split(v, x0):
    up, um = v[:3 * N], v[3 * N:]
    Us = (up - um).reshape(N, 3)
    def step(x, u):
        return env1.rk4_step(x, u, H), None
    xT, _ = jax.lax.scan(step, x0, Us)
    return jnp.sum(up + um) * H + W * jnp.sum(xT * xT)

fg = jax.jit(jax.value_and_grad(I_split))
BOUNDS = [(0.0, U)] * (6 * N)


def solve(x0, extra_starts=()):
    x0j = jnp.asarray(x0, dtype=jnp.float64)
    def fun(v):
        f, g = fg(jnp.asarray(v), x0j)
        return float(f), np.asarray(g, dtype=float)
    rng = np.random.default_rng(int(abs(x0).sum() * 1000) % 2**32)
    pkill = np.zeros((N, 3)); pkill[:, 0] = np.clip(-6.0 * x0[0], -U, U)
    starts = [np.zeros((N, 3)), pkill, rng.uniform(-50, 50, (N, 3))] + list(extra_starts)
    best = (np.inf, None)
    for U0 in starts:
        v0 = np.concatenate([np.maximum(U0, 0).ravel(), np.maximum(-U0, 0).ravel()])
        r = minimize(fun, v0, jac=True, method="L-BFGS-B", bounds=BOUNDS,
                     options={"maxiter": 8000, "maxfun": 30000, "ftol": 1e-15, "gtol": 1e-9, "maxcor": 30})
        if r.fun < best[0]:
            best = (float(r.fun), (r.x[:3 * N] - r.x[3 * N:]).reshape(N, 3))
    return best


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))
    import mamrs_teacher as mt
    uni, logr, hbox, idx = make_points()
    X_unseen = mt.make_point_sets(n_total=10000, n_meta=500, seed=0)[1]
    I_om = np.load(HERE.parent / "I_star_v2_omega.npy")[:200]
    X = np.concatenate([uni, logr, X_unseen[idx], hbox])
    group = np.array(["uniform"] * 400 + ["logradius"] * 400 + ["omega"] * 200 + ["hbox"] * 200)
    I_star = np.full(len(X), np.nan); I_star[800:1000] = I_om       # для Ω I* уже посчитан
    if OUT.exists():
        prev = np.load(OUT); I_star = np.where(np.isnan(I_star), prev["I_star"], I_star)
    t0 = time.time()
    todo = [i for i in range(len(X)) if np.isnan(I_star[i])]
    for n, i in enumerate(todo):
        I_star[i], _ = solve(X[i])
        if (n + 1) % 25 == 0 or n + 1 == len(todo):
            np.savez(OUT, X=X, group=group, I_star=I_star, box=BOX)
            print(f"I*: {n + 1}/{len(todo)} за {time.time() - t0:.0f} с", flush=True)
    np.savez(OUT, X=X, group=group, I_star=I_star, box=BOX)
    for gname in ["uniform", "logradius", "omega", "hbox"]:
        m = group == gname
        print(f"{gname}: n={m.sum()}, I* среднее {np.nanmean(I_star[m]):.1f}, медиана {np.nanmedian(I_star[m]):.1f}")

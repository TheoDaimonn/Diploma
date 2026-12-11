"""Достижимый минимум в классе регуляторов статьи: градиентная минимизация критерия по тем же 144 коэффициентам.

    python run_bound.py warm PATH SECONDS OUT   — старт с учителя PATH, базис как в mamrs_teacher
    python run_bound.py cold SCALE SEED SECONDS OUT — случайный старт, базис 1, 2x~ - 1

Задача подбора учителя такой проверкой не решается: нужен только ответ, достижимо ли 167 при наших U и Q.
"""
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import mamrs_teacher as mt

kind = sys.argv[1]
if kind == "cold":
    def leg(x, L, lo, hi):
        s = (jnp.asarray(x)[..., None] - lo) / (hi - lo)
        return jnp.concatenate([jnp.ones_like(s), 2.0 * s - 1.0][:L], axis=-1)
    mt.leg = leg
    scale, seed, seconds, out = float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    x0 = np.random.default_rng(seed).normal(0.0, scale, 144)
else:
    m = mt.load_model(sys.argv[2])
    seconds, out = float(sys.argv[3]), sys.argv[4]
    x0 = np.concatenate([m["theta_u"].ravel(), m["theta_k"].ravel()])

X = mt.start_grid()
meas_idx = (int(mt.IDX["r"]), int(mt.IDX["p"]))


def obj(theta):
    tu, tk = theta[:48].reshape(3, 16), theta[48:].reshape(3, 2, 16)
    return jnp.mean(mt.batch_cost(tu, tk, X, "incomplete", meas_idx, 100))


fg = jax.jit(jax.value_and_grad(obj))
best = [np.inf, x0]
deadline = time.time() + seconds


class Stop(Exception):
    pass


def fun(v):
    if time.time() > deadline:
        raise Stop
    f, g = fg(jnp.asarray(v))
    f, g = float(f), np.asarray(g, dtype=float)
    if not np.isfinite(f):
        return 1e12, np.zeros_like(v)
    if f < best[0]:
        best[0], best[1] = f, np.array(v)
    return f, g


x = x0
try:
    for _ in range(1000):                       # L-BFGS застревает на изломах |u|, поэтому перезапуски с шумом
        r = minimize(fun, x, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 4000})
        x = best[1] + np.random.default_rng(_).normal(0.0, 1e-3 * (np.abs(best[1]).mean() + 1e-3), 144)
except Stop:
    pass
json.dump({"kind": kind, "start": sys.argv[2:-2], "J": best[0], "theta": best[1].tolist()}, open(out, "w"))
print(kind, sys.argv[2:-2], best[0], flush=True)

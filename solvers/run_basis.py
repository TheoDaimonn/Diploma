"""Проверка базиса из раздела 3 статьи: p(n, x) задан формулой от x~ = (x - lo) / (hi - lo).

    python run_basis.py VARIANT BOX SEED0 SECONDS OUT

VARIANT: unit   — сдвинутые многочлены Лежандра 1, 2x~ - 1;
         sqrt   — они же с множителем sqrt(2n + 1), ортонормированные по x~ на [0, 1];
         literal — формула как напечатана: C(2n, n) x~^n.
"""
import json
import sys
import time

import jax.numpy as jnp

import mamrs_teacher as mt

variant, box, seed0, seconds, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]


def leg(x, L, lo, hi):
    s = (jnp.asarray(x)[..., None] - lo) / (hi - lo)
    if variant == "literal":
        return jnp.concatenate([jnp.ones_like(s), 2.0 * s][:L], axis=-1)
    P = jnp.concatenate([jnp.ones_like(s), 2.0 * s - 1.0][:L], axis=-1)
    return P * jnp.sqrt(2.0 * jnp.arange(L) + 1.0) if variant == "sqrt" else P


mt.leg = leg
deadline = time.time() + seconds
seed = seed0
while time.time() < deadline:
    t0 = time.time()
    m = mt.train(mode="incomplete", meas=("r", "p"), d=27, seed=seed, Bmax=1, Smax=1, M=15, R=8e-5,
                 L=2000, r_init=5, box=box)
    with open(out, "a") as f:
        f.write(json.dumps({"variant": variant, "box": box, "seed": seed, "J": m["J_full"], "t": time.time() - t0}) + "\n")
    seed += 1

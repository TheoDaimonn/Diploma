"""Метаэвристический учитель для среды 1: мини-батч адаптивный случайный поиск (MAMRS).

Метод и постановка — Пантелеев, Лобанов (2021), разделы 3–4 и 5.

Структура:
    u_j(t, x_hat) = sat( g_j(t, x_hat) ),   g_j = sum_{i0..i3} c_j[i0,i1,i2,i3] q_i0(t) p_i1(x1) p_i2(x2) p_i3(x3)
    x_hat' = f(x_hat, u) + K(t, x_hat) (z - h(x_hat)),   K_ij — то же разложение с коэффициентами k_ij
Коэффициенты c_j (управление) и k_ij (наблюдатель) ищутся одновременно MAMRS.
Критерий пучка: среднее по мини-батчу из d стартов от I(x0), см. формулу (13) статьи.

Режимы:
    'full'       — полная информация: управление зависит от истинного состояния, наблюдателя нет;
    'incomplete' — неполная информация: регулятор видит z = h(x), x_hat восстанавливает наблюдатель.

Допущения (в тексте статьи не приведено, подобраны здесь):
    - границы коэффициентов поиска [-1, 1];
    - множество возможных оценок Q = [Q_LO, Q_HI]^3 для базиса по состоянию;
    - число случайных стартовых точек r_init, максимум итераций L, число стартов Smax и проходов Bmax
      задаются параметрами (статья приводит только M, R, Bmax и N).
"""
import importlib.util
import pathlib
from functools import partial

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax import lax

# ---------------------------------------------------------------- среда (параметры модели)

_ENV_PATH = pathlib.Path(__file__).resolve().parents[1] / "envs" / "first-env.py"
_spec = importlib.util.spec_from_file_location("env1", _ENV_PATH)
env1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(env1)

T_END = env1.T_END
OMEGA_LO = env1.OMEGA_LO
OMEGA_HI = env1.OMEGA_HI
U_MAX = env1.U_MAX
TERM_W = env1.TERM_W
IDX = env1.IDX
MEAS_DEFAULT = env1.MEAS_DEFAULT

# ---------------------------------------------------------------- константы метода

N_SIDE = 3                    # по 3 значения на ось: N = 27 стартов (как в статье)
L_T = 2                       # масштаб усечения по времени
L_X = 2                       # масштаб усечения по каждой компоненте состояния (статья: L = 2)
F_DIM = L_T * L_X ** 3        # число членов разложения одной функции (16)
Q_LO, Q_HI = -10.0, 30.0      # допущение: множество возможных значений оценки состояния
X0_HAT = np.array([24.0, 15.0, 13.0])   # начальная оценка из статьи (пример 1)
ALPHA = 1.618                 # коэффициент растяжения
BETA = 0.618                  # коэффициент сжатия
COEF_BOX = 5.0                # границы начальных коэффициентов [-COEF_BOX, COEF_BOX] (допущение)
T0_STEP = 1.0                 # начальный шаг поиска t0 (шаг 0 алгоритма статьи)


def start_grid(centers=False):
    """27 стартов из Omega (N = N1 N2 N3 = 27).

    По умолчанию — равномерная сетка с границами: p in {23, 24, 25}, q, r in {13, 14, 15},
    такие старты видны на рисунках 1 и 5 статьи. centers=True — центры подобластей,
    как в разделе 3 статьи.
    """
    if centers:
        axes = [OMEGA_LO[k] + (np.arange(N_SIDE) + 0.5) * (OMEGA_HI[k] - OMEGA_LO[k]) / N_SIDE
                for k in range(3)]
    else:
        axes = [np.linspace(OMEGA_LO[k], OMEGA_HI[k], N_SIDE) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return jnp.asarray(grid)


def make_point_sets(n_total=1000, n_meta=100, seed=0):
    """Равномерная случайная выборка из Omega, разбитая на две части.

    X_meta   — n_meta точек, на которых учитель оптимизируется (метаэвристика их видит);
    X_unseen — остальные n_total - n_meta точек, которых метаэвристика не видела.
    Части не пересекаются; выборка фиксирована сидом.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(OMEGA_LO, OMEGA_HI, size=(n_total, 3))
    perm = rng.permutation(n_total)
    return X[perm[:n_meta]], X[perm[n_meta:]]


# ---------------------------------------------------------------- базисы

def leg(x, L, lo, hi):
    """Ортонормированные сдвинутые многочлены Лежандра на [lo, hi]. Возвращает (..., L)."""
    s = 2.0 * (jnp.asarray(x)[..., None] - lo) / (hi - lo) - 1.0
    P = [jnp.ones_like(s), s]
    for k in range(1, L - 1):
        P.append(((2 * k + 1) * s * P[k] - k * P[k - 1]) / (k + 1))
    P = jnp.concatenate(P[:L], axis=-1)
    k = jnp.arange(L)
    return jnp.sqrt((2 * k + 1) / (hi - lo)) * P


def features(t, xh):
    """Вектор базисных функций (F_DIM,) или (d, F_DIM) для времени t и оценок xh (d, 3)."""
    q = leg(t, L_T, 0.0, T_END)                 # (L_T,)
    # оценки состояния лежат в Q (допущение статьи), поэтому вход базиса ограничивается Q
    P = leg(jnp.clip(xh, Q_LO, Q_HI), L_X, Q_LO, Q_HI)   # (d, 3, L_X)
    phi = jnp.einsum("i,da,db,dc->diabc", q, P[:, 0], P[:, 1], P[:, 2])
    return phi.reshape(xh.shape[0], -1)         # (d, F_DIM), порядок индексов (i0, i1, i2, i3)


def control(theta_u, t, xh):
    """u(t, xh) = sat(g(t, xh)); theta_u (3, F_DIM). Возвращает (d, 3)."""
    g = features(t, xh) @ theta_u.T
    return jnp.clip(g, -U_MAX, U_MAX)


def gain(theta_k, t, xh):
    """Матрица K(t, xh) формы (d, 3, 2); theta_k (3, 2, F_DIM)."""
    return jnp.einsum("df,ijf->dij", features(t, xh), theta_k)


# ---------------------------------------------------------------- моделирование пучка

def _f_batch(X, U):
    p, q, r = X[:, 0], X[:, 1], X[:, 2]
    return jnp.stack([U[:, 0] / 6.0, U[:, 1] - 0.2 * r * p, 0.2 * (U[:, 2] + p * q)], axis=1)


def _make_rhs(mode, meas_idx, theta_u, theta_k):
    """Правая часть для Y = (X, Xh, c): истинное состояние, оценка, накопленная стоимость."""

    def rhs(t, Y):
        X, Xh = Y[:, :3], Y[:, 3:6]
        if mode == "full":
            U = control(theta_u, t, X)
        else:
            U = control(theta_u, t, Xh)
        dX = _f_batch(X, U)
        dc = jnp.sum(jnp.abs(U), axis=1)
        if mode == "full":
            dXh = dX
        else:
            K = gain(theta_k, t, Xh)
            innov = X[:, meas_idx] - Xh[:, meas_idx]        # z - h(x_hat)
            dXh = _f_batch(Xh, U) + jnp.einsum("dij,dj->di", K, innov)
        return jnp.concatenate([dX, dXh, dc[:, None]], axis=1)

    return rhs


@partial(jax.jit, static_argnames=("mode", "meas_idx", "n_steps"))
def batch_cost(theta_u, theta_k, X0, mode, meas_idx, n_steps):
    """Вектор I(x0) для стартов X0 (d, 3): интеграл стоимости плюс терминальный штраф."""
    d = X0.shape[0]
    h = T_END / n_steps
    if mode == "full":
        Xh0 = X0
    else:
        Xh0 = jnp.broadcast_to(jnp.asarray(X0_HAT), (d, 3))
    Y0 = jnp.concatenate([X0, Xh0, jnp.zeros((d, 1))], axis=1)
    rhs = _make_rhs(mode, meas_idx, theta_u, theta_k)

    def step(Y, i):
        t = i * h
        k1 = rhs(t, Y)
        k2 = rhs(t + h / 2, Y + h / 2 * k1)
        k3 = rhs(t + h / 2, Y + h / 2 * k2)
        k4 = rhs(t + h, Y + h * k3)
        return Y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), None

    Y, _ = lax.scan(step, Y0, jnp.arange(n_steps))
    XT = Y[:, :3]
    return Y[:, 6] + TERM_W * jnp.sum(XT * XT, axis=1)


# ---------------------------------------------------------------- MAMRS

def mamrs(batch_loss, dim, n_starts, d, rng, box=COEF_BOX, t0=1.0, proj=np.inf,
          Bmax=1, Smax=1, M=15, R=8e-5, L=60, r_init=5):
    """Мини-батч адаптивный случайный поиск (алгоритм раздела 4 статьи, шаги 0–12).

    batch_loss(theta, idx) — средний критерий по мини-батчу стартов с индексами idx.
    box — границы начальных коэффициентов [-box, box]; t0 — начальный шаг поиска.
    Возвращает лучший вектор theta и значение его последней оценки по батчу.
    """
    def new_batch():
        return rng.choice(n_starts, size=d, replace=False)

    best_theta, best_val = None, np.inf
    history = []
    for _ in range(Bmax):                       # проходы
        for _ in range(Smax):                   # старты
            # шаг 3: r случайных начальных точек, берется лучшая
            trials = rng.uniform(-box, box, size=(r_init, dim))
            idx = new_batch()
            vals = [batch_loss(th, idx) for th in trials]
            K = trials[int(np.argmin(vals))]
            t_step, l, j = t0, 0, 1
            while True:
                # шаги 4–5: направление и пробная точка
                xi = rng.uniform(-1.0, 1.0, size=dim)
                y = np.clip(K + t_step * xi / np.linalg.norm(xi), -proj, proj)
                idx = new_batch()
                fK = batch_loss(K, idx)
                fy = batch_loss(y, idx)
                # шаг 6: успешный шаг с растяжением
                if fy < fK:
                    z = np.clip(K + ALPHA * (y - K), -proj, proj)
                    if batch_loss(z, idx) < fK:
                        K = z
                        t_step *= ALPHA
                        l += 1
                        j = 1
                        if l >= L:
                            break
                        continue
                # шаг 7: неудачный шаг
                if j < M:
                    j += 1
                    continue
                if t_step <= R:
                    break
                t_step *= BETA
                j = 1
            # шаги 8–9: лучшее значение по запуску
            fK = batch_loss(K, new_batch())
            history.append(fK)
            if fK < best_val:
                best_val, best_theta = fK, K.copy()
    return best_theta, best_val, history


# ---------------------------------------------------------------- обучение учителя

def train(mode="incomplete", d=10, seed=0, meas=MEAS_DEFAULT, n_steps=100,
          Bmax=1, Smax=1, M=15, R=8e-5, L=60, r_init=5, box=COEF_BOX, t0=T0_STEP,
          X_train=None, proj=np.inf):
    """Ищет коэффициенты учителя.

    mode='full'       — dim = 3 F_DIM (только управление);
    mode='incomplete' — dim = 3 F_DIM + 6 F_DIM (управление и наблюдатель).
    X_train — набор стартов (n, 3), на котором оптимизируется учитель; по умолчанию сетка 27 точек.
    Параметры M, R, Bmax — из статьи; Smax, L, r_init — допущения.
    """
    rng = np.random.default_rng(seed)
    meas_idx = tuple(int(IDX[name]) for name in meas)
    n_u = 3 * F_DIM
    n_k = 3 * 2 * F_DIM if mode == "incomplete" else 0
    dim = n_u + n_k
    X_all = start_grid() if X_train is None else jnp.asarray(X_train, dtype=jnp.float64)
    n_starts = X_all.shape[0]
    if d > n_starts:
        raise ValueError(f"d={d} больше числа стартов обучения {n_starts}")

    def split(theta):
        tu = jnp.asarray(theta[:n_u]).reshape(3, F_DIM)
        tk = (jnp.asarray(theta[n_u:]).reshape(3, 2, F_DIM) if n_k
              else jnp.zeros((3, 2, F_DIM)))
        return tu, tk

    def batch_loss(theta, idx):
        tu, tk = split(theta)
        X0 = X_all[jnp.asarray(idx)]
        v = float(jnp.mean(batch_cost(tu, tk, X0, mode, meas_idx, n_steps)))
        # нефинитный критерий (переполнение при больших коэффициентах) считаем худшим значением
        return v if np.isfinite(v) else np.inf

    theta, val, hist = mamrs(batch_loss, dim, n_starts, d, rng, box=box, t0=t0, proj=proj,
                             Bmax=Bmax, Smax=Smax, M=M, R=R, L=L, r_init=r_init)
    tu, tk = split(theta)
    J_full = float(jnp.mean(batch_cost(tu, tk, X_all, mode, meas_idx, n_steps)))
    return {"theta_u": np.asarray(tu), "theta_k": np.asarray(tk), "J_full": J_full,
            "J_last_batch": val, "history": hist, "mode": mode, "meas": meas, "d": d}


def evaluate(model, n_steps=100, X=None):
    """Средний критерий по набору стартов X (n, 3) для обученного учителя.

    По умолчанию X — сетка из 27 стартов. Возвращает среднее и вектор I по стартам.
    """
    meas_idx = tuple(int(IDX[name]) for name in model["meas"])
    X = start_grid() if X is None else jnp.asarray(X, dtype=jnp.float64)
    I = batch_cost(jnp.asarray(model["theta_u"]), jnp.asarray(model["theta_k"]),
                   X, model["mode"], meas_idx, n_steps)
    return float(jnp.mean(I)), np.asarray(I)


@partial(jax.jit, static_argnames=("mode", "meas_idx", "n_steps"))
def _rollout_states(theta_u, theta_k, x0, mode, meas_idx, n_steps):
    """Траектории одного старта x0 (3,): истинное состояние и оценка на каждом шаге, (N+1, 7)."""
    h = T_END / n_steps
    X0 = x0[None, :]
    Xh0 = X0 if mode == "full" else jnp.asarray(X0_HAT)[None, :]
    Y0 = jnp.concatenate([X0, Xh0, jnp.zeros((1, 1))], axis=1)
    rhs = _make_rhs(mode, meas_idx, theta_u, theta_k)

    def step(Y, i):
        t = i * h
        k1 = rhs(t, Y)
        k2 = rhs(t + h / 2, Y + h / 2 * k1)
        k3 = rhs(t + h / 2, Y + h / 2 * k2)
        k4 = rhs(t + h, Y + h * k3)
        Y = Y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return Y, Y[0]

    _, Ys = lax.scan(step, Y0, jnp.arange(n_steps))
    return jnp.concatenate([Y0[0][None, :], Ys], axis=0)


def save_model(model, path):
    """Сохраняет обученный учитель в .npz (коэффициенты и режим)."""
    np.savez(path, theta_u=model["theta_u"], theta_k=model["theta_k"],
             mode=model["mode"], meas=np.array(model["meas"]), J_full=model["J_full"])


def load_model(path):
    """Загружает учитель из .npz, сохраненного save_model."""
    z = np.load(path, allow_pickle=False)
    return {"theta_u": z["theta_u"], "theta_k": z["theta_k"], "mode": str(z["mode"]),
            "meas": tuple(z["meas"].tolist()), "J_full": float(z["J_full"])}


def infer(model, omega=None, n_steps=100):
    """Инференс обученного учителя на множестве стартов omega (2 формы (n, 3) или None).

    Для каждого старта считает траектории состояния, оценки наблюдателя и управления,
    а также значение критерия I. По умолчанию берутся 27 стартов сетки Omega.
    Возвращает словарь: t (N+1,), x0 (n, 3), x (n, N+1, 3), xh (n, N+1, 3), u (n, N, 3),
    I (n,), I_mean и config (параметры, нужные для повторного запуска).
    """
    omega = start_grid() if omega is None else jnp.asarray(omega, dtype=jnp.float64)
    tu = jnp.asarray(model["theta_u"])
    tk = jnp.asarray(model["theta_k"])
    mode = model["mode"]
    meas_idx = tuple(int(IDX[name]) for name in model["meas"])
    h = T_END / n_steps

    xs, xhs, us, I = [], [], [], []
    for x0 in np.asarray(omega):
        Y = np.asarray(_rollout_states(tu, tk, jnp.asarray(x0), mode, meas_idx, n_steps))
        x, xh = Y[:, :3], Y[:, 3:6]
        # управление на шаге k считается от оценки в начале шага, как в обучении
        u = np.stack([np.asarray(control(tu, k * h, jnp.asarray(xh[k:k + 1] if mode != "full"
                                                              else x[k:k + 1]))[0])
                      for k in range(n_steps)])
        xs.append(x)
        xhs.append(xh)
        us.append(u)
        I.append(float(Y[-1, 6] + TERM_W * np.sum(x[-1] ** 2)))

    return {
        "t": np.linspace(0.0, T_END, n_steps + 1),
        "x0": np.asarray(omega),
        "x": np.stack(xs), "xh": np.stack(xhs), "u": np.stack(us),
        "I": np.array(I), "I_mean": float(np.mean(I)),
        "config": {"mode": mode, "meas": tuple(model["meas"]), "n_steps": n_steps,
                   "U_MAX": U_MAX, "COEF_BOX": COEF_BOX, "Q": (Q_LO, Q_HI), "L_T": L_T, "L_X": L_X,
                   "X0_HAT": X0_HAT.tolist()},
    }


def zero_control_cost(n_steps=100):
    """Средний критерий при нулевом управлении: нижний ориентир для сравнения."""
    zero_u = jnp.zeros((3, F_DIM))
    I = batch_cost(zero_u, jnp.zeros((3, 2, F_DIM)), start_grid(), "full", (0,), n_steps)
    return float(jnp.mean(I))

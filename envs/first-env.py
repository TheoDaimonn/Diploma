"""Среда 1: угловое движение твердого спутника (Пантелеев, Лобанов, 2021, раздел 5).

Безразмерная модель на t in [0, 1]:
    p' = u1 / 6
    q' = u2 - 0.2 r p
    r' = 0.2 (u3 + p q)
Начальные состояния равномерно распределены в Omega = [23, 25] x [13, 15] x [13, 15].
Критерий: I = int_0^1 (|u1| + |u2| + |u3|) dt + 10^3 (p(1)^2 + q(1)^2 + r(1)^2).

Неполная информация: регулятор видит только z = h(x), две компоненты из трех.
По умолчанию z = (r, p) (случай A статьи). Истинное состояние x возвращается в info
только для анализа и регулятором использоваться не должно.

Ограничения на управление в статье заданы параллелепипедом, числа в тексте раздела 5
не приведены. Здесь U_MAX — допущение. При |u| <= 10 стабилизация невозможна: из
p' = u1/6 за время 1 нельзя изменить p на 24. Поэтому по умолчанию U_MAX = 1000.

Открытый вопрос: из уравнения p' = u1/6 следует, что интеграл |u1| не меньше ~6 p0 ~ 144,
а статья приводит J = 98.8 для полной информации. Нужно сверить уравнения и критерий
по полному тексту статьи.
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import gymnasium as gym
from gymnasium import spaces

T_END = 1.0
OMEGA_LO = np.array([23.0, 13.0, 13.0])   # нижние границы Omega
OMEGA_HI = np.array([25.0, 15.0, 15.0])   # верхние границы Omega
U_MAX = 1000.0                            # допущение: |u_j| <= U_MAX (в статье не приведено)
TERM_W = 1e3                              # вес терминального штрафа
IDX = {"p": 0, "q": 1, "r": 2}            # индексы компонент состояния
MEAS_DEFAULT = ("r", "p")                 # случай A статьи


def rhs(x, u):
    """Правая часть безразмерной модели. x = (p, q, r), u = (u1, u2, u3)."""
    p, q, r = x[0], x[1], x[2]
    return jnp.stack([u[0] / 6.0, u[1] - 0.2 * r * p, 0.2 * (u[2] + p * q)])


def rk4_step(x, u, h):
    """Один шаг RK4 при постоянном управлении u на отрезке h."""
    k1 = rhs(x, u)
    k2 = rhs(x + h / 2 * k1, u)
    k3 = rhs(x + h / 2 * k2, u)
    k4 = rhs(x + h * k3, u)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def running_cost(u, h):
    """Вклад на шаге в интеграл: sum_j |u_j| * h."""
    return jnp.sum(jnp.abs(u)) * h


def terminal_cost(x):
    """Терминальный штраф: 10^3 (p^2 + q^2 + r^2)."""
    return TERM_W * jnp.sum(x * x)


_rk4_step_jit = jax.jit(rk4_step)
_running_cost_jit = jax.jit(running_cost)
_terminal_cost_jit = jax.jit(terminal_cost)


class Env1(gym.Env):
    """Стабилизация углового движения спутника с неполной информацией о состоянии."""

    metadata = {"render_modes": [], "render_fps": 30}

    def __init__(self, meas=MEAS_DEFAULT, n_steps=100, u_max=U_MAX, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.meas_idx = np.array([IDX[name] for name in meas])
        self.n_steps = n_steps
        self.dt = T_END / n_steps
        self.u_max = u_max

        # действие: управление u1, u2, u3
        self.action_space = spaces.Box(low=-u_max, high=u_max, shape=(3,), dtype=np.float32)
        # наблюдение: время и две измеряемые компоненты
        big = np.full(3, np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(low=-big, high=big, dtype=np.float32)

        self.x = None  # истинное состояние (p, q, r), jnp-массив
        self.k = 0     # номер шага

    def reset(self, seed=None, options=None):
        """Начинает движение из x0 (равномерно из Omega или options['x0'])."""
        super().reset(seed=seed)
        if options is not None and "x0" in options:
            x0 = np.asarray(options["x0"], dtype=float)
        else:
            x0 = self.np_random.uniform(OMEGA_LO, OMEGA_HI)
        self.x = jnp.asarray(x0)
        self.k = 0
        return self._obs(), {"x": np.asarray(self.x)}

    def step(self, action):
        """Один шаг: постоянное управление на отрезке dt, интегрирование, награда и признаки конца."""
        u = jnp.clip(jnp.asarray(action, dtype=jnp.float64).reshape(3), -self.u_max, self.u_max)
        cost = _running_cost_jit(u, self.dt)
        self.x = _rk4_step_jit(self.x, u, self.dt)
        self.k += 1

        reward = -float(cost)
        truncated = self.k >= self.n_steps   # движение заканчивается по времени T_END
        if truncated:
            reward -= float(_terminal_cost_jit(self.x))

        info = {"x": np.asarray(self.x), "u": np.asarray(u), "t": self.k * self.dt}
        return self._obs(), reward, False, truncated, info

    def render(self):
        return None

    def close(self):
        pass

    def _obs(self):
        # наблюдение регулятора: время и измеряемые компоненты z = h(x)
        z = np.asarray(self.x)[self.meas_idx]
        return np.concatenate([[self.k * self.dt], z]).astype(np.float32)


def simulate_motion(policy, x0, n_steps=100, meas=MEAS_DEFAULT):
    """Прогон движения из x0 под законом policy(t, z) -> u (3,).

    Возвращает словарь массивов: t, x (N+1, 3), u (N, 3), cost (полный критерий I).
    """
    env = Env1(meas=meas, n_steps=n_steps)
    obs, info = env.reset(options={"x0": x0})
    ts, xs, us = [0.0], [info["x"]], []
    total = 0.0
    done = False
    while not done:
        u = np.asarray(policy(float(obs[0]), obs[1:]), dtype=np.float32)
        obs, reward, _, done, info = env.step(u)
        ts.append(info["t"])
        xs.append(info["x"])
        us.append(info["u"])
        total -= reward
    return {"t": np.array(ts), "x": np.array(xs), "u": np.array(us), "cost": total}

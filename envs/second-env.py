"""Gymnasium-среда для модельного примера Пантелеева и Каранэ (2024), таблица 1.

Объект:     x1' = u,  x2' = x1,  t in [0, 2],  u in R
Начало:     x2(0) = -4/3 * x1(0),  x1(0) in Omega~ = [0.5, 2.5]
Критерий:   I = 1/2 * int_0^2 u^2 dt + 1/2 * (x1(2)^2 + x2(2)^2)

Неполная обратная связь: политика видит только (t, x1). Координата x2 возвращается
в `info` для анализа и политикой использоваться не должна.

Награда = -I: на каждом шаге штраф -1/2 u^2 dt, на последнем шаге дополнительно
терминальный штраф -1/2 (x1^2 + x2^2).
Управление на шаге считается постоянным (удержание нулевого порядка). Для линейного
объекта шаг интегрируется точно, поэтому дискретная стоимость совпадает с I для
кусочно-постоянного управления.
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import gymnasium as gym
from gymnasium import spaces

T_END = 2.0
OMEGA = (0.5, 2.5)     # диапазон x1(0)
B1 = (0.0, 3.0)        # диапазон x1, на котором в статье заданы W и psi
U_MAX = 10.0           # ограничение действия для gym; в статье u in R, здесь лишь границы action space


@jax.jit
def _step(z, u, h):
    """Точный шаг с удержанием управления нулевого порядка для x1' = u, x2' = x1 на отрезке h.

    Возвращает новое состояние и стоимость шага.
    """
    x1, x2 = z
    z_new = jnp.stack([x1 + u * h, x2 + x1 * h + 0.5 * u * u * h * h])
    return z_new, 0.5 * u * u * h


@jax.jit
def _terminal_cost(z):
    # терминальная часть критерия: 1/2 (x1^2 + x2^2) в конце горизонта
    return 0.5 * (z[0] ** 2 + z[1] ** 2)


class Env2(gym.Env):
    """Оптимальное управление с неполной обратной связью на модельном примере статьи."""

    metadata = {"render_modes": [], "render_fps": 30}

    def __init__(self, n_steps=100, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.n_steps = n_steps          # число шагов на горизонте [0, 2]
        self.dt = T_END / n_steps

        # действие: скалярное управление u; наблюдение: (t, x1), без x2
        self.action_space = spaces.Box(low=-U_MAX, high=U_MAX, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([0.0, B1[0]], dtype=np.float32),
            high=np.array([T_END, B1[1]], dtype=np.float32),
            dtype=np.float32,
        )

        self.z = None  # текущее состояние (x1, x2) как jnp-массив; заполняется в reset
        self.k = 0     # номер текущего шага

    def reset(self, seed=None, options=None):
        """Начинает эпизод из x1(0) (случайно из Omega~, если не задано options['x1_0']) и x2(0) = -4/3 x1(0)."""
        super().reset(seed=seed)
        if options is not None and "x1_0" in options:
            x1_0 = float(options["x1_0"])
        else:
            x1_0 = float(self.np_random.uniform(*OMEGA))
        self.z = jnp.array([x1_0, -4.0 / 3.0 * x1_0])
        self.k = 0
        return self._obs(), {"x2": float(self.z[1])}

    def step(self, action):
        """Один шаг: применяет управление, возвращает наблюдение, награду и признаки окончания эпизода."""
        u = jnp.clip(jnp.asarray(action, dtype=jnp.float64).reshape(()), -U_MAX, U_MAX)
        self.z, cost = _step(self.z, u, self.dt)
        self.k += 1

        reward = -float(cost)
        truncated = self.k >= self.n_steps  
        if truncated:
            reward -= float(_terminal_cost(self.z))

        info = {"x2": float(self.z[1]), "t": self.k * self.dt}
        return self._obs(), reward, False, truncated, info

    def render(self):
        return None

    def close(self):
        pass

    def _obs(self):
        return np.array([self.k * self.dt, float(self.z[0])], dtype=np.float32)

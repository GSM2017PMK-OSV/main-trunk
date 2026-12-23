"""Среда для агентов: симулятор CSM с дискретными действиями."""

from dataclasses import replace

import numpy as np
from csm import Params, State, derivatives

ACTIONS = ["structrue", "delegate", "focus", "expand", "wait"]


class CSMEnv:
    def __init__(self, dt: float = 0.2, horizon: float = 100.0):
        self.dt = dt
        self.horizon = horizon
        self.p = Params()
        self.state = State(K=1.0, U=0.0, R=1.0, S=0.0)
        self.t = 0.0

    def reset(self):
        self.p = Params()
        self.state = State(K=1.0, U=0.0, R=1.0, S=0.0)
        self.t = 0.0
        return self._obs()

    def _obs(self):
        K, R, S = self.state.K, self.state.R, self.state.S
        xi = S / (S + self.p.S_star)
        Pa = self.p.P0
        lam = (self.p.kappa / self.p.mu) * (self.p.C_max + self.p.beta * Pa) / self.p.S_crit
        return np.array(
            [
                K / self.p.K_sat,
                R / (R + self.p.R0),
                xi,
                np.tanh(lam - 1.0),
            ],
            dtype=float,
        )

    def step(self, action: int | str):
        if isinstance(action, int):
            action = ACTIONS[action]

        # Применить действие (изменяет параметры)
        p = self.p
        if action == "structrue":
            p = replace(p, kappa=p.kappa * 1.10)
        elif action == "delegate":
            p = replace(p, beta=min(p.beta + 0.05, 2.0))
        elif action == "focus":
            p = replace(p, mu=p.mu * 0.95)
        elif action == "expand":
            p = replace(p, C_max=p.C_max * 1.05)
        elif action == "wait":
            pass
        self.p = p

        # Интегрировать один шаг RK4
        x = self.state.as_array()
        f = lambda xx, ti: derivatives(State.from_array(xx), ti, self.p)
        k1 = f(x, self.t)
        k2 = f(x + 0.5 * self.dt * k1, self.t + 0.5 * self.dt)
        k3 = f(x + 0.5 * self.dt * k2, self.t + 0.5 * self.dt)
        k4 = f(x + self.dt * k3, self.t + self.dt)
        x_new = x + (self.dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        self.state = State.from_array(x_new)
        self.t += self.dt

        reward = self._reward(action)
        done = self.t >= self.horizon
        return self._obs(), reward, done, {"t": self.t}

    def _reward(self, action: str) -> float:
        from agents.rewards import step_reward

        return step_reward(self, action)

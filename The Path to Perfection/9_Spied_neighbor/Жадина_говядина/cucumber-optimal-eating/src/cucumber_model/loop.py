"""Замыкающий цикл: решение -> действие -> реальность -> обучение -> повтор."""
import time
import numpy as np
from .model import CucumberModel, ModelParams
from .memory import Memory, Episode
from .metrics import reward, rolling_reward, trend
from .learner import adapt_agents
from .drift import DriftDetector
from .feedback import simulate_reality


class ContinuousLoop:
    def __init__(self, params: ModelParams, memory: Memory | None = None,
                 agents=None, seed: int = 42):
        self.params = params
        self.agents = agents or [__import__("cucumber_model.social", fromlist=["SocialAgent"]).SocialAgent("wolf"),
                                 __import__("cucumber_model.social", fromlist=["SocialAgent"]).SocialAgent("sheep")]
        self.memory = memory or Memory()
        self.rng = np.random.default_rng(seed)
        self.drift = DriftDetector()

    def step(self, i: int) -> Episode:
        model = CucumberModel(self.params, self.agents)
        sol = model.solve()

        fb = simulate_reality(sol, rng=self.rng)

        ep = Episode(
            t=time.time(),
            params=self.params.__dict__.copy(),
            shares=fb.observed_shares,
            t_wash=sol.t_wash,
            c_after=fb.observed_contamination,
            objective=sol.objective,
            sheep_safe=fb.observed_sheep_safe,
        )
        ep.reward = reward(ep)
        self.memory.add(ep)

        # обучение
        self.agents = adapt_agents(self.agents, self.memory.recent(20))

        # детектор дрейфа
        is_drift = self.drift.update(ep.reward)
        if is_drift:
            print(f"[step {i}] ⚠️ Дрейф обнаружен — сбрасываем веса к базовым")
            self.agents = [type(a)(a.name, a.alpha, a.beta, 2.0, 1.5, 1.0, a.u_min)
                           for a in self.agents]

        return ep

    def run(self, steps: int = 100, verbose: bool = True):
        for i in range(steps):
            ep = self.step(i)
            if verbose and i % 10 == 0:
                r = rolling_reward(self.memory.recent(50))
                tr = trend(self.memory.recent(50))
                print(f"step {i:3d} | reward={ep.reward:+.3f} | "
                      f"rolling={r:+.3f} | trend={tr:+.4f} | "
                      f"sheep_safe={ep.sheep_safe}")
        return self.memory

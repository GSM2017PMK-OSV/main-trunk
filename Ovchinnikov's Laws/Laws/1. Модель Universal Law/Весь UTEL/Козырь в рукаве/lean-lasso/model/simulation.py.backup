"""Монте-Карло симуляция захвата."""

import numpy as np

from .balloon import Balloon
from .lasso import Lasso


class Simulation:
    def __init__(self, cfg, seed=42):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.trajectory = []
        self.results = []

    def run(self):
        cfg = self.cfg
        n = int(cfg.T_END / cfg.DT)
        hits, safe = 0, 0

        for _ in range(cfg.N_TRIALS):
            balloon = Balloon(
                cfg.BALLOON_MASS,
                cfg.BALLOON_RADIUS,
                cfg.BALLOON_PRESSURE,
                cfg.FILM_THICKNESS,
                cfg.FILM_STRENGTH,
                cfg.CONTACT_LENGTH,
                cfg.THETA,
                cfg.SIGMA,
                rng=self.rng,
            )
            lasso = Lasso(
                cfg.LASSO_RADIUS, cfg.LASSO_MASS, cfg.HORSE_SPEED, cfg.THROW_SPEED, wind=(cfg.WIND_SPEED, 0, 0)
            )

            hit_time = None
            for step in range(n):
                t = step * cfg.DT
                balloon.step(cfg.DT)
                target = balloon.capture_point()
                if hit_time is None and lasso.hits(target, t):
                    hit_time = t
                    break

            if hit_time is not None:
                hits += 1
                T = cfg.LASSO_MASS * (cfg.HORSE_SPEED + cfg.THROW_SPEED) / 0.1
                if T <= balloon.max_tension():
                    safe += 1

            self.results.append({"hit": hit_time is not None, "safe": safe})

        P_hit = hits / cfg.N_TRIALS
        P_safe = safe / max(hits, 1)
        return {"P_hit": P_hit, "P_safe": P_safe, "P_total": P_hit * P_safe}

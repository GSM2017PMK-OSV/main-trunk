"""Рекомендатель оптимальной стратегии."""

from ..config import DEFAULT_CONFIG, ModelConfig
from ..core.game import GameModel
from ..core.noise import g_max, p_success, t_required


class Recommender:
    def __init__(self, cfg: ModelConfig = DEFAULT_CONFIG):
        self.cfg = cfg
        self.game = GameModel(cfg)

    def recommend(self, p0: float = 0.4, g: int = 10) -> dict:
        c = self.cfg
        p = p_success(p0, c.n, g, c.q, c.gamma)
        T = t_required(p, c.eta)
        gm = g_max(1.0, c.c_min, c.n, c.q)
        res = self.game.decide()
        warnings = []
        if g > gm:
            warnings.append("декогеренция: g > g_max — снизить n или q")
        if T * c.cost_shor(1) > c.budget:
            warnings.append("превышен бюджет — снизить T или n")
        return {
            "strategy": res.strategy,
            "sigma": res.sigma_star,
            "p_theta_star": res.p_theta_star,
            "p": p,
            "T": T,
            "g_max": gm,
            "utility": res.utility,
            "warnings": warnings,
        }

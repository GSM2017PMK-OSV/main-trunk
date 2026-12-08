"""Игровой слой: выбор стратегии."""

from dataclasses import dataclass

from ..config import DEFAULT_CONFIG, ModelConfig


@dataclass
class GameResult:
    p_theta_star: float
    sigma_star: float
    strategy: str
    utility: float


class GameModel:
    def __init__(self, cfg: ModelConfig = DEFAULT_CONFIG):
        self.cfg = cfg

    def p_theta_star(self) -> float:
        c = self.cfg
        c_dj, c_s = c.cost_dj(), c.cost_shor()
        return (c_s - c_dj) / (c.V - c_dj + c.L)

    def sigma_star(self) -> float:
        c = self.cfg
        c_s = c.cost_shor()
        return (c.V - c_s) / (c.V - c_s + c.L)

    def eu_dj(self) -> float:
        c = self.cfg
        c_dj = c.cost_dj()
        return (1 - c.p_theta) * (c.V - c_dj) + c.p_theta * (-c.L)

    def eu_s(self) -> float:
        c = self.cfg
        return c.V - c.cost_shor()

    def decide(self) -> GameResult:
        c = self.cfg
        p_star = self.p_theta_star()
        if c.p_theta < p_star:
            return GameResult(p_star, 0.0, "DJ (блицкриг)", self.eu_dj())
        if c.p_theta > p_star:
            return GameResult(p_star, 1.0, "Shor (осада+QFT)", self.eu_s())
        s = self.sigma_star()
        u = s * self.eu_dj() + (1 - s) * self.eu_s()
        return GameResult(p_star, s, "смешанная", u)

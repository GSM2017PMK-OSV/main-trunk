from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from .layers import Layer1, Layer2, Layer3, Layer4, Layer5
from .logger import logger
from .validation import validate_x


@dataclass
class Thresholds:
    lambda_1_star: float = 8.28
    lambda_4_star: float = 1.0
    kappa_critical: float = 0.1
    delta_critical: float = 0.1
    Pi_ratio_star: float = 1.0


@dataclass
class Widths:
    eps_1: float = 0.166
    w_2: float = 0.05
    w_3: float = 0.05
    w_4: float = 0.05
    w_5: float = 0.05


@dataclass
class UnifiedModel:
    thresholds: Thresholds = field(default_factory=Thresholds)
    widths: Widths = field(default_factory=Widths)
    alphas: Dict[int, int] = field(default_factory=lambda: {i: 1 for i in range(1, 6)})

    def layers(self):
        return {
            1: Layer1(self.thresholds.lambda_1_star, self.widths.eps_1),
            2: Layer2(self.thresholds.kappa_critical, self.thresholds.delta_critical),
            3: Layer3(self.widths.w_3),
            4: Layer4(self.thresholds.lambda_4_star, self.widths.w_4),
            5: Layer5(self.thresholds.Pi_ratio_star, self.widths.w_5),
        }

    def active_layers(self):
        return {i: layer for i, layer in self.layers().items() if self.alphas.get(i, 0) == 1}

    def is_consistent(self, x: np.ndarray, tol: float = 1e-6) -> bool:
        validate_x(x)
        lam, mu, S = x
        for i, layer in self.active_layers().items():
            if not layer.check(lam, mu, S, tol):
                logger.info("Слой %d не выполнен для x=%s", i, x)
                return False
        return True

    def consistency_report(self, x: np.ndarray) -> Dict[int, bool]:
        validate_x(x)
        lam, mu, S = x
        return {i: layer.check(lam, mu, S) for i, layer in self.active_layers().items()}

    def full_set_consistent(self) -> bool:
        return self.thresholds.lambda_1_star < self.thresholds.lambda_4_star

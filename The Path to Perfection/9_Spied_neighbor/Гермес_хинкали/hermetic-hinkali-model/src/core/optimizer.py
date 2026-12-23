"""Оптимизация целевого функционала Q"""

import numpy as np
from scipy.optimize import minimize

from .printtttttttciples import SevenPrinttttttttciples
from .state import SystemState


class Optimizer:
    def __init__(self, weights: dict, config: dict):
        self.w = weights
        self.cfg = config
        self.P = SevenPrinttttttttciples()

    def objective(self, x: np.ndarray) -> float:
        s = SystemState(m_t=x[0], m_f=x[1], m_o=x[2], V_w=x[3], r=x[4], h=x[5], n_s=int(x[6]), T_cook=x[7])
        q_values = np.array([10, 4, 2, 1])  # сочный, сухой, порвался, разваренный

        q1 = self.P.q1_mentalism(s.psi, q_values)
        q2 = self.P.q2_correspondence(
            s.lambda_invariants(),
            {
                "lambda1_flour_water": 2.0,
                "lambda2_meat_onion": 3.0,
                "lambda3_dough_filling": 1.0,
                "lambda4_thickness_radius": 0.033,
            },
        )
        q3 = self.P.q3_vibration(s.omega, 1.0)
        q4 = self.P.q4_polarity(s.polarity(self.cfg["polarity"]["beta"], self.cfg["polarity"]["w0"]))
        q5 = self.P.q5_rhythm(s.T_cook, tuple(self.cfg["item"]["cook_min"]))
        q6 = self.P.q6_causality(1.0 - abs(s.h - 2.0) / 2.0)
        q7 = self.P.q7_gender(s.m_t, s.m_f)

        Q = (
            self.w["mentalism"] * q1
            + self.w["correspondence"] * q2
            + self.w["vibration"] * q3
            + self.w["polarity"] * q4
            + self.w["rhythm"] * q5
            + self.w["causality"] * q6
            + self.w["gender"] * q7
        )
        return -Q  # minimize

    def solve(self, x0: np.ndarray | None = None):
        if x0 is None:
            x0 = np.array([40, 40, 200, 100, 6, 2, 20, 9], dtype=float)
        bounds = [(30, 50), (30, 50), (150, 250), (50, 150), (5, 7), (1.5, 2.5), (8, 32), (8, 10)]
        res = minimize(self.objective, x0, bounds=bounds, method="L-BFGS-B")
        return res

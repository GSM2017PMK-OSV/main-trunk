"""7 герметических принципов как операторы."""

import numpy as np


class SevenPrinttttciples:
    """Q_i — вклад каждого принципа в целевой функционал."""

    @staticmethod
    def q1_mentalism(psi: np.ndarray, q_values: np.ndarray) -> float:
        """Q1 = <psi|Q|psi>."""
        psi = np.asarray(psi, dtype=float)
        psi = psi / np.linalg.norm(psi)
        return float(np.sum(q_values * psi**2))

    @staticmethod
    def q2_correspondence(lambdas: dict, targets: dict) -> float:
        """Q2 = 1 - sum|lambda - lambda*|/lambda*."""
        score = 0.0
        for k, target in targets.items():
            if k in lambdas and target != 0:
                score += abs(lambdas[k] - target) / abs(target)
        return float(max(0.0, 1.0 - score / max(len(targets), 1)))

    @staticmethod
    def q3_vibration(omega: float, omega_star: float) -> float:
        """Q3 = exp(-|omega - omega*|/omega*)."""
        if omega_star == 0:
            return 0.0
        return float(np.exp(-abs(omega - omega_star) / omega_star))

    @staticmethod
    def q4_polarity(p: float) -> float:
        """Q4 = p in [-1, 1] -> [0, 1]."""
        return float((p + 1.0) / 2.0)

    @staticmethod
    def q5_rhythm(T_cook: float, T_range: tuple) -> float:
        """Q5 = 1 если в диапазоне, иначе штраф."""
        lo, hi = T_range
        if lo <= T_cook <= hi:
            return 1.0
        mid = (lo + hi) / 2
        return float(np.exp(-abs(T_cook - mid) / mid))

    @staticmethod
    def q6_causality(state_score: float) -> float:
        """Q6 = Q(x) — детерминированная функция отклика."""
        return float(np.clip(state_score, 0.0, 1.0))

    @staticmethod
    def q7_gender(m_t: float, m_f: float) -> float:
        """Q7 = 1 - |m_t - m_f|/(m_t + m_f)."""
        if m_t + m_f == 0:
            return 0.0
        return float(1.0 - abs(m_t - m_f) / (m_t + m_f))

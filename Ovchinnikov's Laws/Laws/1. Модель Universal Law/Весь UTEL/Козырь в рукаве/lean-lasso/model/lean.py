"""Lean-анализ: 8 видов потерь + диаграмма спагетти."""

import numpy as np


class LeanAnalyzer:
    LOSS_NAMES = [
        "Перемещения",
        "Ожидание",
        "Лишняя обработка",
        "Дефекты",
        "Запасы",
        "Движения",
        "Транспортировка",
        "Нереализованный потенциал",
    ]

    def __init__(
        self,
        path_xy,
        optimal_len,
        optimal_tension,
        rope_len,
        rope_opt,
        n_defects,
        quiet_used,
        quiet_total,
        hand_speed,
        transport,
    ):
        self.path_xy = np.asarray(path_xy)
        self.optimal_len = optimal_len
        self.optimal_tension = optimal_tension
        self.rope_len = rope_len
        self.rope_opt = rope_opt
        self.n_defects = n_defects
        self.quiet_used = quiet_used
        self.quiet_total = max(quiet_total, 1)
        self.hand_speed = hand_speed
        self.transport = transport

    def path_length(self):
        d = np.diff(self.path_xy, axis=0)
        return np.sum(np.linalg.norm(d, axis=1))

    def losses(self, tension_series=None):
        tension_series = tension_series or np.array([self.optimal_tension])
        return {
            "Перемещения": max(0.0, self.path_length() - self.optimal_len),
            "Ожидание": 0.0,  # заполняется в симуляции
            "Лишняя обработка": float(np.sum((tension_series - self.optimal_tension) ** 2)),
            "Дефекты": float(self.n_defects),
            "Запасы": abs(self.rope_len - self.rope_opt),
            "Движения": float(self.hand_speed),
            "Транспортировка": float(self.transport),
            "Нереализованный потенциал": 1.0 - self.quiet_used / self.quiet_total,
        }

    def total(self, tension_series=None):
        return sum(self.losses(tension_series).values())

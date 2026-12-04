"""
«Сыночек» — AI-агент.

Рекомендации для нейросети:
- вход: N (число транзакций), контекст;
- выход: ID, предупреждение при Δk < 0;
- проверка: P_attack ≤ 1e-9.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..attack_probability import attack_probability, required_f
from ..id_generator import delta_k, generate_id, triangular_number


@dataclass
class SonAgent:
    N: int
    p: float = 0.4
    target: float = 1e-9

    def __post_init__(self) -> None:
        if self.N < 0:
            raise ValueError("N должно быть >= 0")

    def compute(self) -> dict:
        k = self.N * 2
        T_k = triangular_number(k)
        dk = delta_k(self.N)
        ID = generate_id(self.N)
        f_req = required_f(self.N, self.p, self.target)
        P = attack_probability(self.N, f_req, self.p)
        return {
            "N": self.N,
            "k": k,
            "T_k": T_k,
            "delta_k": dk,
            "ID": ID,
            "f_required": f_req,
            "P_attack": P,
            "inverted": dk < 0,
            "warning": (
                "Человеческое усилие: Δk < 0 (перевёрнутый треугольник)"
                if dk < 0
                else "Божественное усилие: Δk ≥ 0"
            ),
        }

    def recommend(self) -> str:
        info = self.compute()
        if info["P_attack"] > self.target:
            return (
                f"P_attack={info['P_attack']:.2e} > {self.target}. "
                f"Увеличьте f до {info['f_required']} или N."
            )
        return (
            f"Безопасно: f={info['f_required']}, "
            f"P_attack={info['P_attack']:.2e}."
        )

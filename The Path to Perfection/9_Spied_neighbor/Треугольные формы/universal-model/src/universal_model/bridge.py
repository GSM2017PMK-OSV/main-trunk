"""
Мостик «текст ↔ математика ↔ код».

Инструмент = (Вход) → (Мостик) → (Выход) → (Проверка) → (Решение).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict


@dataclass
class Bridge:
    """Мостик между тремя языками описания."""
    text: str
    math: str
    code: str
    check: Callable[[Any], bool]

    def translate_to_math(self) -> Dict[str, str]:
        return {"text": self.text, "math": self.math}

    def translate_to_code(self) -> Dict[str, str]:
        return {"math": self.math, "code": self.code}

    def verify(self, value: Any) -> bool:
        return bool(self.check(value))


BRIDGES = {
    "triangular": Bridge(
        text="Треугольное число",
        math="T_k = k(k+1)/2",
        code="k*(k+1)//2",
        check=lambda k: (k >= 0),
    ),
    "delta": Bridge(
        text="Адаптивный сдвиг",
        math="Δk = T_k - N",
        code="T_k - N",
        check=lambda N: (N >= 0),
    ),
    "modulation": Bridge(
        text="Модуляция",
        math="(·) mod M",
        code="% M",
        check=lambda x: (x >= 0),
    ),
    "inversion": Bridge(
        text="Перевёрнутый треугольник (человеческое усилие)",
        math="Δk < 0 ⟺ T_k < N",
        code="delta < 0",
        check=lambda pair: (pair[0] < 0) == (pair[1] < 0),
    ),
}


def apply_bridge(name: str, value: Any) -> Any:
    if name not in BRIDGES:
        raise KeyError(f"Неизвестный мостик: {name}")
    bridge = BRIDGES[name]
    if not bridge.verify(value):
        raise ValueError(f"Проверка мостика '{name}' не пройдена")
    return bridge

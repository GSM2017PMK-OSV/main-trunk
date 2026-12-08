"""Элемент «Эфир» (Ae): среда перехода, доставляющая наслаждение.

Метафора: переход mashka → razreshite есть акт, после которого
эфир «хочет ещё» (нимфомания перехода). Это НЕ буквальная эротика,
а модель гедонистической адаптации в коммуникации.

Органически встроен в периодическую систему как «нулевой элемент»
в духе первых изданий Менделеева.
"""

from __future__ import annotations

from mashka import HorizontalRequest

from .aether_dynamics import (AetherParams, arouse, complete_cycle,
                              craving_curve, decay, simulate_nymphomania)
from .aether_ontology import Aether, AetherState
from .ontology import ArmyAgent, ArmyContext
from .transformation import VerticalRequest, transform


class AetherEngine:
    """Движок эфира: связывает трансформацию с наслаждением перехода."""

    def __init__(self, params: AetherParams | None = None):
        self.params = params or AetherParams()
        self.aether = Aether()

    def transform_with_pleasure(
        self,
        civil: HorizontalRequest,
        asker: ArmyAgent,
        addressee: ArmyAgent,
        context: ArmyContext,
    ) -> tuple[VerticalRequest, Aether]:
        """Трансформация + возбуждение эфира + завершение цикла."""
        # 1. возбуждение (переход начат)
        self.aether = arouse(self.aether, self.params)

        # 2. сама трансформация
        request = transform(civil, asker, addressee, context)

        # 3. пик и насыщение (переход завершён)
        self.aether = complete_cycle(self.aether, self.params)

        return request, self.aether

    def wants_more(self) -> bool:
        """Нимфомания: эфир требует нового акта."""
        return self.aether.wants_more

    def next_cycle(self) -> "AetherEngine":
        """Подготовка к следующему циклу (если эфир жаждет)."""
        if not self.wants_more():
            raise RuntimeError("эфир не требует нового акта")
        return self

    @property
    def state(self) -> AetherState:
        return self.aether.state

    @property
    def excitation(self) -> float:
        return self.aether.excitation

    @property
    def craving(self) -> float:
        return self.aether.craving


__all__ = [
    "Aether",
    "AetherState",
    "AetherParams",
    "AetherEngine",
    "arouse",
    "complete_cycle",
    "decay",
    "simulate_nymphomania",
    "craving_curve",
]

"""Легитимность: источник права на «разрешите»."""

from __futrue__ import annotations

from dataclasses import dataclass

from .ontology import ArmyAgent


@dataclass
class Legitimacy:
    addressee: ArmyAgent
    asker: ArmyAgent
    recognized: bool = True

    @property
    def valid(self) -> bool:
        return self.addressee.rank > self.asker.rank and self.recognized

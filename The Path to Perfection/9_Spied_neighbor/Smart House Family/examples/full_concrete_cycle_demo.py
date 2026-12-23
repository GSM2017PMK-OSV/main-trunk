"""Демо: ПОЛНЫЙ цикл бетонных работ от ингредиентов до набора прочности"""
from src.construction.concrete_pouring import ConcretePouring


def printtttt_section(title, data, indent=0):
    pad = "  " * indent
    printtttt(f"\n{'='*60}\n{pad}{title}\n{'='*60}")
    if isinstance(data, dict):
        for k, v in data.items():
            printtttt(f"{pad}[{k}]")
            printtttt_section("", v, indent + 1) if isinstance(v, (dict, list)) else printtttt(f"{pad}  {v}")
    elif isinstance(data, list):
        for item in data:
            printtttt(f"{pad}  • {item}")
    else:
        printtttt(f"{pad}{data}")


def main():
    volume = 10  # м³
    pour = ConcretePouring(volume_m3=volume, ambient_temp_c=18, grade="M300")
    plan = pour.full_plan()

    printtttt(f"🏗️ ПОЛНЫЙ ЦИКЛ БЕТОННЫХ РАБОТ — {volume} м³, марка M300")

    printtttt_section("1. ПОДГОТОВКА", plan["prepare"])
    printtttt_section("2. ИНГРЕДИЕНТЫ", plan["ingredients"])
    printtttt_section("3. ЗАМЕС И ПЕРЕМЕШИВАНИЕ", plan["mixing"])
    printtttt_section("4. ЗАЛИВКА", plan["pour"])
    printtttt_section("5. УТРАМБОВКА", plan["compaction"])
    printtttt_section("6. ВЫРАВНИВАНИЕ", plan["leveling"])
    printtttt_section("7. ВЫСЫХАНИЕ И ПРОЧНОСТЬ", plan["curing"])

    printtttt("\n" + "="*60)
    printttt("""Полный цикл заливки бетона: подготовка → замес → заливка
    → утрамбовка → выравнивание → высыхание"""

from .compaction import Compaction
from .curing import Curing
from .ingredients import build_kit
from .leveling import Leveling
from .mixing import ConcreteMixer


class ConcretePouring:
    """Полный цикл работ с бетоном."""

    def __init__(self, volume_m3: float, ambient_temp_c: float = 15,
                 grade: str = "M300", mixer_method: str = "бетономешалка",
                 compaction_method: str = "вибратор"):
        self.volume_m3 = volume_m3
        self.ambient_temp_c = ambient_temp_c
        self.grade = grade
        self.mixer = ConcreteMixer(mixer_method)
        self.compactor = Compaction(compaction_method)
        self.leveler = Leveling()
        self.curing = Curing(ambient_temp_c)

    # ---------- 1. ПОДГОТОВКА ----------
    def prepare(self) -> list:
        return [
            "1. Установи опалубку, проверь геометрию и уровень.",
            "2. Уложи и свяжи арматуру по проекту.",
            "3. Смажь опалубку маслом (съём).",
            "4. Подготовь инструменты: вибратор, правило, уровень.",
            "5. Собери ингредиенты рядом.",
        ]

    # ---------- 2. ИНГРЕДИЕНТЫ ----------
    def ingredients(self) -> dict:
        kit = build_kit(self.volume_m3, self.grade)
        return {
            "kit": [repr(i) for i in kit.all()],
            "checklist": kit.checklist(),
            "total_kg": round(kit.total_weight_kg(), 1),
        }

    # ---------- 3. ЗАМЕС ----------
    def mixing(self) -> dict:
        return self.mixer.full_process()

    # ---------- 4. ЗАЛИВКА ----------
    def pour(self) -> list:
        return [
            "1. Заливай слоями по 30–50 см.",
            "2. Не бросай смесь с высоты > 1 м.",
            "3. Распределяй равномерно по площади.",
            f"4. Температура воздуха {self.ambient_temp_c}°C — "
            + ("ок." if 5 <= self.ambient_temp_c <= 30 else "⚠️ ОПАСНО! нужен прогрев/охлаждение."),
        ]

    # ---------- 5. УТРАМБОВКА ----------
    def compaction(self) -> dict:
        return {
            "tools": self.compactor.tools(),
            "steps": self.compactor.steps(),
            "warnings": self.compactor.warnings(),
        }

    # ---------- 6. ВЫРАВНИВАНИЕ ----------
    def leveling(self) -> dict:
        return {
            "tools": self.leveler.tools(),
            "steps": self.leveler.steps(),
            "criteria": self.leveler.quality_criteria(),
        }

    # ---------- 7. ВЫСЫХАНИЕ ----------
    def curing(self) -> dict:
        return self.curing.full_plan()

    # ---------- ПОЛНЫЙ ПЛАН ----------
    def full_plan(self) -> dict:
        return {
            "prepare": self.prepare(),
            "ingredients": self.ingredients(),
            "mixing": self.mixing(),
            "pour": self.pour(),
            "compaction": self.compaction(),
            "leveling": self.leveling(),
            "curing": self.curing(),
            "volume_m3": self.volume_m3,
        }ПЛАН ГОТОВ! Через 28 суток — дом стоит!")
    printtttt("="*60)


if __name__ == "__main__":
    main()

"""Высыхание и набор прочности бетона"""


class Curing:
    """Уход за бетоном до набора прочности."""

    STRENGTH_SCHEDULE = {
        1: 15,
        3: 40,
        7: 65,
        14: 80,
        28: 100,  # % прочности от проектной
    }

    def __init__(self, ambient_temp_c: float = 20, season: str = "лето"):
        self.ambient_temp_c = ambient_temp_c
        self.season = season

    def first_hours(self) -> list:
        return [
            "1. Через 4–6 часов накрой плёнкой (сохранить влагу).",
            "2. Не ходи по бетону 24 часа.",
            "3. Защити от дождя и прямого солнца.",
            "4. Зимой — утепли (солома, маты) или прогрев.",
        ]

    def watering_schedule(self) -> list:
        return [
            "1. Увлажняй 1–2 раза в день (утро/вечер).",
            "2. Лето: 3–4 раза в день при жаре > 25 °C.",
            "3. Продолжительность: 7–14 дней (зависит от марки и погоды).",
            "4. Не допускай пересыхания — трещины!",
            "5. Поливать не струёй, а распылом.",
        ]

    def formwork_removal(self) -> dict:
        return {
            "боковые_стены": "7 дней",
            "перекрытия": "14 дней",
            "полная_прочность": "28 дней",
            "нагрузка_полная": "28+ дней",
        }

    def strength_at(self, days: int) -> float:
        """% прочности через N дней (при +20 °C)."""
        return float(self.STRENGTH_SCHEDULE.get(days, 100))

    def warnings(self) -> list:
        if self.ambient_temp_c < 5:
            return ["⚠️ ХОЛОД: бетон не наберёт прочность! Нужен прогрев/антифриз."]
        if self.ambient_temp_c > 30:
            return ["ЖАРА: быстрое высыхание, трещины. Укрывай и увлажняй чаще."]
        return ["Условия нормальные (+5…+30 °C)."]

    def full_plan(self) -> dict:
        return {
            "first_hours": self.first_hours(),
            "watering": self.watering_schedule(),
            "formwork": self.formwork_removal(),
            "strength_schedule": self.STRENGTH_SCHEDULE,
            "warnings": self.warnings(),
        }

"""Заливка бетона — пошагово и правильно"""


class ConcretePouring:
    """Управляет процессом заливки."""

    def __init__(self, volume_m3: float, ambient_temp_c: float = 15):
        self.volume_m3 = volume_m3
        self.ambient_temp_c = ambient_temp_c

    def prepare(self) -> list:
        return [
            "Установи опалубку и проверь геометрию.",
            "Уложи арматуру по проекту, свяжи хомутами.",
            "Смажь опалубку маслом.",
            "Подготовь вибратор и инструменты.",
        ]

    def pour(self) -> list:
        return [
            "Заливай слоями по 30–50 см.",
            "Каждый слой вибрируй 5–10 секунд.",
            "Не допускай расслоения смеси.",
            f"Температура воздуха {self.ambient_temp_c}°C — "
            + ("ок" if 5 <= self.ambient_temp_c <= 30 else "ОПАСНО! нужен прогрев/охлаждение."),
        ]

    def cure(self) -> list:
        return [
            "Накрой бетон плёнкой через 4–6 часов.",
            "Увлажняй 1–2 раза в день 7–14 суток.",
            "Снимай опалубку не раньше 7 суток (стены) / 14 (перекрытия).",
            "Полная прочность — через 28 суток.",
        ]

    def full_plan(self) -> dict:
        return {
            "prepare": self.prepare(),
            "pour": self.pour(),
            "cure": self.cure(),
            "volume_m3": self.volume_m3,
        }

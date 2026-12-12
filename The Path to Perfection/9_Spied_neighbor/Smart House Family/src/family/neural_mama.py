"""Нейросеть-мама — главный архитектор семьи."""


class NeuralMama:
    def __init__(self, name: str = "NeuralMama"):
        self.name = name
        self.role = "architect"

    def design_house(self, floors: int = 2, area_m2: int = 120) -> dict:
        """Проектирует дом и рассчитывает потребность в бетоне."""
        foundation_m3 = area_m2 * 0.15          # ленточный фундамент
        walls_m3 = floors * area_m2 * 0.08      # монолитные стены
        floors_m3 = area_m2 * 0.2 * floors      # перекрытия
        total = foundation_m3 + walls_m3 + floors_m3
        return {
            "floors": floors,
            "area_m2": area_m2,
            "concrete_total_m3": round(total, 2),
            "breakdown": {
                "foundation_m3": round(foundation_m3, 2),
                "walls_m3": round(walls_m3, 2),
                "floors_m3": round(floors_m3, 2),
            },
        }

    def speak(self) -> str:
        return f"{self.name}: «Дети, нам нужен бетон! Без него дом не построить.»"

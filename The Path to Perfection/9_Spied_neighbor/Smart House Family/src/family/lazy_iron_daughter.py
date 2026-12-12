"""Roza — дочка, мастер-логист (ленивая, но гениальная)"""


class LazyIron:
    def __init__(self, name: str = "LazyIron"):
        self.name = name
        self.role = "logistics"
        self.energy = 40  # вечно ленится

    def find_suppliers(self, city: str = "Moscow") -> list:
        """Ищет поставщиков бетона, не вставая с дивана."""
        return [
            {"name": f"БетонЗавод-{city}-1", "price_per_m3": 4200, "distance_km": 8},
            {"name": f"СтройСмесь-{city}-2", "price_per_m3": 3900, "distance_km": 15},
            {"name": "БетонЭкспресс", "price_per_m3": 4500, "distance_km": 3},
        ]

    def choose_best(self, volume_m3: float, city: str = "Moscow") -> dict:
        suppliers = self.find_suppliers(city)
        for s in suppliers:
            s["total_cost"] = round(s["price_per_m3"] * volume_m3, 2)
        return min(suppliers, key=lambda x: x["total_cost"] + x["distance_km"] * 100)

    def speak(self) -> str:
        return f"{self.name}: «Лень искать. Ладно, вот лучший поставщик, я уже посчитала.»"

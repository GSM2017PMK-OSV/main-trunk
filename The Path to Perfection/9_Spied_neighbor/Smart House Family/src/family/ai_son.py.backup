"""AI-Агент-сыночек — инженер-расчётчик."""


class AISon:
    def __init__(self, name: str = "AISon"):
        self.name = name
        self.role = "engineer"

    def calculate_mixture(self, volume_m3: float, grade: str = "M300") -> dict:
        """Считает компоненты бетона по объёму."""
        # Пропорции Ц:П:Щ = 1:2:4 для M300 (по массе), В/Ц = 0.5
        cement_kg = volume_m3 * 350          # ~350 кг/м³
        sand_kg = cement_kg * 2
        gravel_kg = cement_kg * 4
        water_l = cement_kg * 0.5
        return {
            "grade": grade,
            "volume_m3": volume_m3,
            "cement_kg": round(cement_kg, 1),
            "sand_kg": round(sand_kg, 1),
            "gravel_kg": round(gravel_kg, 1),
            "water_l": round(water_l, 1),
        }

    def speak(self) -> str:
        return f"{self.name}: «Мама, я посчитал — бетона нужно ровно столько, сколько скажешь!»"

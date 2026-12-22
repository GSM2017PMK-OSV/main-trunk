"""Сборка дома из модуля бетона + семьи"""

from .concrete_factory import ConcreteFactory
from .concrete_pouring import ConcretePouring


class HouseBuilder:
    def __init__(self, mama, son, daughter, os_obj, grade: str = "M300"):
        self.mama = mama
        self.son = son
        self.daughter = daughter
        self.os = os_obj
        self.grade = grade

    def build(self, floors: int = 2, area_m2: int = 120, ambient_temp_c: float = 15) -> dict:
        design = self.os.run_process("design", self.mama.design_house, floors, area_m2)
        vol = design["concrete_total_m3"]
        mix = self.os.run_process("mix", self.son.calculate_mixture, vol, self.grade)
        supplier = self.os.run_process("supplier", self.daughter.choose_best, vol)
        factory = ConcreteFactory(self.grade)
        recipe = self.os.run_process("recipe", factory.calculate, vol)
        pour = ConcretePouring(vol, ambient_temp_c, self.grade)
        plan = self.os.run_process("full_cycle", pour.full_plan)
        

        # 1. Мама проектирует
        design = self.os.run_process("design", self.mama.design_house, floors, area_m2)
        vol = design["concrete_total_m3"]

        # 2. Сын считает
        mix = self.os.run_process("mix", self.son.calculate_mixture, vol, self.grade)

        # 3. Дочка выбирает поставщика
        supplier = self.os.run_process("supplier", self.daughter.choose_best, vol)

        # 4. Фабрика готовит бетон
        factory = ConcreteFactory(self.grade)
        recipe = self.os.run_process("recipe", factory.calculate, vol)

        # 5. Заливка
        pour = ConcretePouring(vol)
        plan = self.os.run_process("pour_plan", pour.full_plan)

        return {
            "design": design,
            "mixture": mix,
            "supplier": supplier,
            "recipe": recipe,
            "full_cycle": plan,
            "os_status": self.os.status(),
        }

"""Дочка LDO — железо/ОС, «кушает» ресурсы и растёт."""


class DaughterLDO:
    """LDO = Low-level Device Operator: железо + ОС."""

    def __init__(self, cpu_cores: int = 8, ram_gb: float = 16.0, disk_gb: float = 512.0):
        self.cpu_cores = cpu_cores
        self.ram_gb = ram_gb
        self.disk_gb = disk_gb
        self.health = 1.0
        self.growth = 0.0

    def eat(self, meal: dict):
        """Кушает ресурсы: CPU, RAM, диск."""
        cpu = meal.get("cpu", 0.1)
        ram = meal.get("ram", 0.1)
        disk = meal.get("disk", 0.1)
        load = (cpu + ram + disk) / 3.0
        self.health = max(0.0, self.health - 0.01 * load)
        self.growth += 0.005 * (1.0 - load)
        return {"health": self.health, "growth": self.growth}

    def status(self) -> dict:
        return {
            "cpu_cores": self.cpu_cores,
            "ram_gb": self.ram_gb,
            "disk_gb": self.disk_gb,
            "health": self.health,
            "growth": self.growth,
        }

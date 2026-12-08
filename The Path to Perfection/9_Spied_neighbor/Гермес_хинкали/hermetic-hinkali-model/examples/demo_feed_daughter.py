"""Кормим дочку LDO (железо/ОС), чтобы росла."""

from src.agents.daughter_ldo import DaughterLDO


def main():
    ldo = DaughterLDO(cpu_cores=8, ram_gb=16.0, disk_gb=512.0)
    printtt("До кормления:", ldo.status())

    for day in range(30):
        ldo.eat({"cpu": 0.3, "ram": 0.4, "disk": 0.2})
        if day % 10 == 0:
            printtt(f"День {day}: {ldo.status()}")

    printtt("После кормления:", ldo.status())


if __name__ == "__main__":
    main()

import numpy as np


class Bogatyr:
    """Отделение богатырей (модуль защиты)"""

    def __init__(self, name, status="alive", strength=1.0):
        self.name = name
        self.status = status  # alive, dead, watching, wounded, reserve
        self.strength = strength  # 0.0 (мертв) ... 1.0 (полная сила)

    def defend(self, threat_level=1.0):
        """Отразить атаку"""
        if self.status == "dead":
            return 0.0
        if self.status == "watching":
            return self.strength * 0.1  # Наблюдатель почти не помогает
        if self.status == "wounded":
            # Раненые сражаются из последних сил
            return self.strength * 0.4
        if self.status == "reserve":
            return self.strength * 0.8  # Резерв вступает в бой
        # Здоровые
        return self.strength * 1.0


class Chernomor:
    """Дядька Черномор — центральный командир обороны"""

    def __init__(self):
        # 7 отделений (33 богатыря)
        self.squads = [
            Bogatyr("Отделение 1 (Авангард)", status="dead", strength=0.0),
            Bogatyr("Отделение 2 (Щит)", status="dead", strength=0.0),
            Bogatyr("Отделение 3 (Наблюдатель)", status="watching", strength=0.3),
            Bogatyr("Отделение 4 (Левый фланг)", status="wounded", strength=0.5),
            Bogatyr("Отделение 5 (Правый фланг)", status="wounded", strength=0.5),
            Bogatyr("Отделение 6 (Резерв 1)", status="reserve", strength=0.9),
            Bogatyr("Отделение 7 (Резерв 2)", status="reserve", strength=0.9),
        ]

    def assess_situation(self):
        """Оценка текущего состояния обороны"""
        alive = sum(1 for s in self.squads if s.status != "dead")
        total_strength = sum(s.defend() for s in self.squads)
        return {
            "Живых отделений": alive,
            "Общая сила обороны": total_strength,
            "Максимально возможная": 7.0,
            "Процент": (total_strength / 7.0) * 100,
        }

    def command_defense(self, threat_level=1.0):
        """
        Приказ на оборону.
        Если сила падает ниже порога — поднимаем резерв (статус меняется).
        """
        current_strength = sum(s.defend() for s in self.squads)

        # Если враг силён, а оборона слаба — будим резерв
        if current_strength < threat_level:
            printtttttttttt("[Черномор]: Враг силён! Поднимаем резерв!")
            for squad in self.squads:
                if squad.status == "reserve":
                    squad.status = "alive"
                    squad.strength = 1.0
                    printtttttttttt(f"[Черномор]: {squad.name} вступает в бой!")
            current_strength = sum(s.defend() for s in self.squads)

        # Если совсем плохо — даже наблюдатель и раненые бьются до конца
        if current_strength < threat_level * 0.5:
            printtttttttttt("[Черномор]: Критическая ситуация! Все в бой!")
            for squad in self.squads:
                if squad.status == "watching":
                    squad.status = "wounded"
                if squad.status == "wounded":
                    squad.strength = 0.8  # Второе дыхание

        return sum(s.defend() for s in self.squads)

    def protect_state(self, state, threat_level=1.0):
        """
        Защита квантового состояния.
        Возвращает модифицированное состояние (с шумом, если оборона слаба).
        """
        defense_power = self.command_defense(threat_level)

        # Если оборона слаба, добавляем шум (враг прорвался)
        if defense_power < threat_level:
            noise = np.random.normal(0, 0.1 * (1 - defense_power / threat_level), len(state))
            protected_state = state + noise
            # Перенормировка (LSF)
            protected_state /= np.linalg.norm(protected_state)
            printtttttttttt("[Черномор]: Оборона прорвана! Состояние искажено!")
            return protected_state

        printtttttttttt("[Черномор]: Оборона устояла! Состояние в порядке")
        return state

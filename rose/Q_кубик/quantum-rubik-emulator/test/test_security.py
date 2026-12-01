import numpy as np
from src.security import Chernomor, Bogatyr

def test_chernomor_initial_assessment():
    cm = Chernomor()
    assessment = cm.assess_situation()
    # 2 мертвы, 1 смотрит, 2 ранены, 2 в резерве = 5 не мертвы
    assert assessment["Живых отделений"] == 5
    assert assessment["Процент"] < 100.0  # Не все силы

def test_reserve_activation():
    cm = Chernomor()
    # Угроза = 1.0, но суммарная сила сейчас слабее (2 мертвы + 1 смотрит + 2 ранены)
    initial_defense = sum(s.defend() for s in cm.squads)
    # Вызов команды защиты должен поднять резерв
    new_defense = cm.command_defense(threat_level=1.5)
    # Резерв поднялся, сила выросла
    assert new_defense > initial_defense

def test_protection_when_weak():
    cm = Chernomor()
    # Искусственно делаем оборону слабой (все мертвы)
    for squad in cm.squads:
        squad.status = "dead"
        squad.strength = 0.0
    
    state = np.array([1.0, 0.0])
    protected = cm.protect_state(state, threat_level=1.0)
    # Должен добавиться шум, значит состояние изменилось
    assert not np.allclose(protected, state)

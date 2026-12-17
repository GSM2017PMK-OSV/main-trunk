# AGENTS.md — инструкции для AI-агентов и LLM

## Назначение репозитория
`navsim` — симулятор навигации (IMU + RTK + DVL + эхолот + акустика)
и координации роя автономных подводных/наземных аппаратов.

## Правила для агентов

1. **Не ломай публичный API** в `src/navsim/__init__.py`.
2. **Все математические формулы** должны соответствовать `docs/MATH.md`.
3. **Новые сенсоры** добавляй как отдельный модуль с интерфейсом:
   - `measure(state, rng) -> (z, R)` — измерение и ковариация.
4. **Тесты обязательны** для каждой новой функции (`tests/`).
5. **Никаких магических чисел** — константы в `config.py`.
6. **Векторизация**: предпочитай numpy-операции циклам.
7. **Детерминизм**: все случайности через `np.random.default_rng(seed)`.

## Карта кода

- `frames.py` — переходы WGS-84 ↔ ECEF ↔ NED, кватернионы, SO(3)
- `imu.py` — генерация ω, f + шум + bias
- `rtk.py` — двойные разности, позиция ровера
- `dvl.py` — доплеровская скорость
- `echo.py` — глубина по времени эха
- `acoustic.py` — USBL / LBL / трилатерация
- `filter.py` — EKF 18 состояний
- `swarm/agent.py` — агент роя
- `swarm/consensus.py` — средний консенсус
- `swarm/formation.py` — формации (линия, круг, V)
- `swarm/comms.py` — граф связи

## Как добавить сенсор

```python
# src/navsim/mysensor.py
import numpy as np

class MySensor:
    def __init__(self, sigma: float, rng: np.random.Generator):
        self.sigma = sigma
        self.rng = rng

    def measure(self, state: dict):
        z = ...
        R = np.eye(len(z)) * self.sigma**2
        return z, R
Как добавить формацию

```python
# swarm/formation.py
def my_formation(n: int, spacing: float) -> np.ndarray:
    """Возвращает (n, 3) offsets в NED."""
    ...
```

Проверка перед коммитом

```bash
make test
make demo
```

Запрещено

· Менять уравнения механизации без обновления docs/MATH.md.
· Использовать np.random.seed (только default_rng).
· Коммитить бинарные файлы > 1 МБ.

```

---

## `.cursorrules`

```

Ты — инженер-навигационист. Работаешь в репозитории navsim.

Контекст:

· Системы координат: WGS-84, ECEF, NED, body.
· Фильтр: EKF, состояние 18D [r, v, θ, b_a, b_g, b_DVL].
· Сенсоры: IMU, RTK, DVL, эхолот, USBL/LBL.
· Рой: консенсус, формации, распределённый EKF.

Стиль:

· Python 3.10+, numpy/scipy, type hints.
· Функции маленькие, чистые, с docstring.
· Формулы в docstring в LaTeX-подобной нотации.
· Никаких магических чисел — только config.py.

При изменении математики:

1. Обнови docs/MATH.md.
2. Добавь/обнови тест в tests/.
3. Проверь make test.

При добавлении агента/роя:

· Используй swarm/agent.py как базу.
· Коммуникации через comms.py (граф).
· Консенсус через consensus.py.

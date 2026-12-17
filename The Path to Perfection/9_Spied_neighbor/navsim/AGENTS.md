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

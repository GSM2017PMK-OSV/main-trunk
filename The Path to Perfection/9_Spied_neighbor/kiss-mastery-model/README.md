markdown
# Kiss Mastery Model 💋

Математическая модель поцелуя: динамика головы, слюноотделение,
синхронизация ритмов и ПД-управление партнёром.

## Установка

```bash
pip install -e ".[dev]"
```

Быстрый старт

```bash
python scripts/run_simulation.py
python scripts/make_plots.py
```

Тесты

```bash
pytest -q
```

Структура модели

Модуль Что моделирует
dynamics.py Затухающий осциллятор головы
saliva.py Баланс слюны + глотание в фазе вдоха
synchronization.py Связанные осцилляторы (Kuramoto)
control.py ПД-регулятор «ведущий–ведомый»
quality.py Функционал качества поцелуя

Для AI-агентов

См. AGENTS.md и .cursorrules.

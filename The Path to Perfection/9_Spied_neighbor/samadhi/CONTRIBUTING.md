# Contributing

1. Форк → ветка `feature/...`
2. `pip install -e ".[dev,viz]"`
3. `pytest -v` — всё зелёное
4. `python -m samadhi --steps 200 --plot` — визуально ок
5. PR с описанием изменения контракта (если есть)

Правила: type hints, docstrings на русском, без тяжёлых зависимостей.

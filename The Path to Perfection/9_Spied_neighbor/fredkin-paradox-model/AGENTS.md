markdown
# AGENTS.md

## Для кодовых агентов (Coder, Reviewer, Tester, Docs)

### Стиль
- Python 3.10+, type hints, dataclasses, `from __future__ import annotations`.
- Без внешних зависимостей кроме numpy/scipy/matplotlib/pytest.
- Ruff + mypy strict обязательны.

### Команды
```bash
make install   # pip install -e ".[dev]"
make test      # pytest -q
make lint      # ruff check src tests
make type      # mypy src
make demo      # все демо
make bench     # бенчмарки
```

Инварианты

· tau > 0, sigma > 0 — всегда проверяются.
· 0 <= p_- < 0.5 < p_+ <= 1.
· G/C -> 0 при delta -> 0 (тест на монотонность).
· Дискретная и непрерывная модели дают согласованные пороги (в пределах точности).

Расширение

· Новые модели: наследуй от базового класса, добавь тест.
· Новые метрики: добавь в utils.py + тест.
· Новые CLI-команды: добавь subparser в cli.py + тест.

Запрещено

· Убирать tau (задача не определена).
· Бесконечная рекурсия без budget.
· Менять сигнатуру solve() без обновления тестов и docs/API.md.
· Коммитить без прохождения make lint type test.

Ревью-чеклист

☐ tau > 0, sigma > 0 проверяются.
☐ Пороги упорядочены.
☐ Тесты покрывают новый код.
☐ Docs обновлены (API.md, MATH.md).
☐ Нет MC там, где можно аналитически.

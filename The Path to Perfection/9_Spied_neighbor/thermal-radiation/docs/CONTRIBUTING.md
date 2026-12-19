# Contributing

## Процесс
1. Fork → branch → commit → PR.
2. Все тесты должны быть зелёными (`pytest -v`).
3. Покрытие не должно падать.
4. Новые функции — с docstring и тестами.
5. Изменения физики — с обновлением `THEORY.md` и `CHANGELOG.md`.

## Стиль
- Python 3.10+, type hints обязательны.
- `ruff` для линтинга, `ruff format` для форматирования.
- Единицы СИ везде, явные преобразования (нм → м).

## Коммиты
Conventional Commits: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`.

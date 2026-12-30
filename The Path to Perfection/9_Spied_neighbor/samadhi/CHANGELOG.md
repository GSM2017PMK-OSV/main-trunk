# Changelog

## [0.2.0] — 2026-12-30
### Added
- CLI (`python -m samadhi`)
- Шум внимания (`noise`) и детерминизм через `rng`
- Многопользовательская медитация (`samadhi.multipractice`)
- Экспорт истории в JSON
- `pyproject.toml`, CI, `conftest.py`
- Тесты на краевые случаи и шум

### Fixed
- Деление на ноль в `max_entropy` при `n_objects == 1`
- Валидация `focus` в диапазоне

## [0.1.0] — 2026-12-30
### Added
- Базовая модель: `Consciousness`, `SamadhiModel`
- Уровни самадхи и классификатор
- Метрики концентрации и слияния
- Визуализация траектории
- Тесты

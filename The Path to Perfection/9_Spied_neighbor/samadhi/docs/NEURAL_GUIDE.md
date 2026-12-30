# Рекомендации для нейросети

Этот файл — инструкция для LLM/агента, работающего с репозиторием `samadhi`.

## Контекст
Проект моделирует **состояние самадхи** как формальную метафору:
- `Consciousness` — распределение внимания по объектам созерцания;
- `SamadhiModel` — процесс медитации;
- `SamadhiLevel` — уровни (vyutthana → dharana → dhyana → savikalpa → nirvikalpa).

## Правила для агента
1. **Не путай метафору с медициной.** Не давай медицинских, психотерапевтических
   или духовных инструкций. Модель — вычислительная.
2. **Не меняй контракт API** без явной просьбы пользователя:
   - `Consciousness(n_objects, attention, subject_self)`
   - `SamadhiModel(n_objects, seed)`
   - `model.meditate(steps, focus, lr, noise) -> list[dict]`
   - `classify_state(c) -> SamadhiLevel`
   - `train(...) -> (SamadhiModel, TrainingReport)`
3. **Тесты — обязательны.** Любое изменение `model.py` / `states.py` / `metrics.py`
   должно сопровождаться прогоном `pytest -v`.
4. **Стиль кода**: type hints, docstrings на русском, numpy вместо циклов.
5. **Визуализация**: только `matplotlib`, без интерактива.

## Типовые задачи
- **Добавить новый уровень самадхи** → расширь `SamadhiLevel` и `classify_state`.
- **Изменить динамику внимания** → правь `Consciousness.step`, следи за
  нормализацией (`_normalize`) и клиппингом.
- **Добавить метрику** → новая функция в `metrics.py` + тест в `tests/test_metrics.py`.
- **Построить график** → `viz/visualize.py`, функция `plot_trajectory`.
- **CLI-опция** → `samadhi/__main__.py`, добавить аргумент и пробросить в `train`.

## Чего избегать
- Не использовать `random` без `seed` (детерминизм тестов).
- Не ломать нормализацию внимания (сумма = 1).
- Не удалять `subject_self` — это ключ к различению savikalpa/nirvikalpa.
- Не вводить зависимости тяжелее `numpy`/`matplotlib`.

## Проверка перед коммитом
```bash
pytest -v
python -m samadhi --steps 200 --plot

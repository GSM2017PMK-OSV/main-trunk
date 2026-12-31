markdown
# River House Model

Математическая модель «речной коммуналки»: архетипы (сом-медведь, щука-волк, окунь-лиса,
уклейка-заяц, карась/лещ-утка) живут в одном доме-биотопе.

Модель объединяет:
- детерминированное ядро Лотки–Вольтерры с зонами и страхом;
- стохастический слой (паника как диффузия, Фоккера–Планка);
- игровой слой (предательство как равновесие Нэша);
- предсказательную надстройку для нового жильца (индекс ниши, зона, устойчивость).

## Установка
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Запуск демо

```bash
python examples/run_demo.py
```

Тесты

```bash
pytest -q
```

Документация

· docs/MODEL.md — уравнения и допущения
· docs/AI_AGENTS.md — рекомендации для нейросети и агентов

markdown
## CI и Docker
- GitHub Actions: `.github/workflows/ci.yml`
- Сборка: `docker build -t river-house . && docker run --rm river-house`

## Бифуркация и чувствительность
```bash
python examples/bifurcation_demo.py
python examples/sensitivity_demo.py
```

· bifurcation.png — график λ_max от силы хищничества новичка
· Точка пересечения нуля — порог вписывания новичка

## YAML-конфиги
```python
from river_house.io_yaml import load_config, save_config
cfg = load_config("configs/default.yaml")
save_config(cfg, "configs/my.yaml")

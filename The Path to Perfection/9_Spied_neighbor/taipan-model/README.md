# Taipan Bite Mathematical Model (educational)

Учебная математическая модель укуса тайпана: нейротоксический,
коагулопатический и тканевой блоки, сведённые в одну систему.

## ⚠️ Дисклеймер
Проект **не медицинский**. Не использовать для реальных расчётов,
диагностики или помощи при укусах. «Противоядие» здесь — математический
порог остановки каскада, а не лекарство.

## Установка
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

Запуск демо

```bash
python scripts/run_demo.py
```

Тесты

```bash
pytest -q
```

Структура

· src/taipan_model/ — модель и параметры
· tests/ — проверки непротиворечивости
· scripts/run_demo.py — численный прогон и графики
· docs/model.md — математика
· docs/ai_agents.md — правила для ИИ-агентов

```

---

## `LICENSE`

```text
MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

## Дополнительно
- `make install` — установка
- `make test` — тесты
- `make demo` — демо и график
- `make lint` — pre-commit
- `docker build -t taipan-model . && docker run --rm taipan-model` — запуск в Docker
- `python scripts/calibrate.py` — подбор дозы под целевое N

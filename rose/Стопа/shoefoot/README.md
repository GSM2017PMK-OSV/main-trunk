# shoefoot — модель «обувь – стопа – мышца» при беге

Учебная/исследовательская модель: вертикальная динамика удара и опоры (две массы), подошва (нелинейн...

> **Маркировка.** Всё, что взято из прошлых ответов сессии, помечено `ДУБЛИКАТ (сессия)`. Всё без ме...
>
> **Важно.** Параметры по умолчанию — условные заготовки, не измерения. Это не медицинский инструмент.

## Установка
```bash
pip install -r requirements.txt
pip install -e .
```

## Быстрый старт
```bash
python -m shoefoot demo --out out/        # графики + рекомендации
python -m shoefoot recommend --sport running --sessions 3 --km 700 --scenario plate
pytest -q                                  # тесты
```

## Структура
```
src/shoefoot/params.py      параметры и пресеты обуви
src/shoefoot/model.py       динамика удара/опоры (RK4)
src/shoefoot/foot.py        МТР-сустав, фасция, жёсткость на изгиб
src/shoefoot/metrics.py     метрики
src/shoefoot/recommend.py   правила рекомендаций
src/shoefoot/viz.py         графики
src/shoefoot/cli.py         командная строка
tests/                      pytest
docs/MODEL.md               математика модели
docs/DUPLICATES.md          что повторяет сессию
```

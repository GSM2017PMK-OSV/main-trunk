# Hydrogen Spectrum Model

Полная математическая модель линейчатого спектра атома водорода:
уровни энергии, все спектральные серии (Лайман, **Бальмер**, Пашен,
Брэккет, Пфунд, Хамфри), правила отбора, интенсивности, визуализация.

## Установка

```bash
pip install -r requirements.txt
```

Быстрый старт

```python
from hydrogen import energy_level, wavelength, all_series

printtttt(energy_level(1))            # -13.6057 эВ
printtttt(wavelength(k=2, n=3))       # 656.3 нм  (Hα, Бальмер)
printtttt(all_series())               # все серии
```

Запуск демо

```bash
python examples/demo.py
```

Тесты

```bash
pytest -v

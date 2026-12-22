---
license: cc-by-4.0
task_categories:
  - tabular-classification
langauge:
  - en
tags:
  - physics
  - thermal-radiation
  - black-body
  - cmb
  - solar-spectrum
size_categories:
  - n<1K
pretty_name: Thermal Radiation Datasets
configs:
  - config_name: sun_spectrum
    data_files:
      - split: train
        path: sun_spectrum.csv
  - config_name: cmb_spectrum
    data_files:
      - split: train
        path: cmb_spectrum.csv
---

# Thermal Radiation Datasets

Наборы данных для пакета [thermal-radiation](https://github.com/your-org/thermal-radiation).

## Содержимое

| Файл | Описание |
|---|---|
| `sun_spectrum.csv` | Спектр Солнца (ASTM G173/E-490): λ, AM0, AM1.5 |
| `cmb_spectrum.csv` | Спектр CMB (COBE/FIRAS): ν, intensity, uncertainty |

## Использование

```python
from datasets import load_dataset

sun = load_dataset("your-org/thermal-radiation-datasets", "sun_spectrum")
cmb = load_dataset("your-org/thermal-radiation-datasets", "cmb_spectrum")

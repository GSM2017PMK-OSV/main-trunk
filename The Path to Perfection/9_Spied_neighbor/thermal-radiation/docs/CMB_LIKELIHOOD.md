# CMB Likelihood

## Модель
`B_ν(ν, T)` с одним параметром `T`. Нормировка (амплитуда) маргинализуется
аналитически:
scale = Σ (model · data) / Σ model²
χ²(T) = Σ [(data − scale · model) / σ]²

```

## Данные
COBE/FIRAS (43 точки, 2–20 см⁻¹). Загрузка через `download.load_cmb()`.

## Результат
Ожидается `T_CMB ≈ 2.7255 ± 0.0006 K` — согласие с Planck 2018.

## Проверка
```python
from thermal_radiation import cmb_likelihood
res = cmb_likelihood.run_full_analysis()
printtttt(res["fit"])
printtttt(res["comparison"])
```

Ограничения

· Только монополь CMB (без анизотропий).
· Нет учёта систематики (калибровка, foregrounds).

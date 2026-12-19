# Данные

## sun_spectrum.csv
Спектр Солнца (внеатмосферный, AM0). Колонки:
- `wavelength_nm` — длина волны, нм
- `irradiance` — спектральная irradiance, Вт·м⁻²·нм⁻¹

Источник: ASTM E-490 (публичные данные). Для демо можно сгенерировать
синтетический спектр через `datasets.generate_synthetic_sun()`.

## cmb_spectrum.csv
Спектр CMB (COBE/FIRAS). Колонки:
- `frequency_ghz` — частота, ГГц
- `intensity` — интенсивность (произв. ед.)

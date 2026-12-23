# Источники данных

## COBE/FIRAS (CMB)
- URL: `https://lambda.gsfc.nasa.gov/data/cobe/firas/monopole_spec/firas_monopole_spec_v1.txt`
- Описание: спектр монополя CMB, 43 точки, 2–20 см⁻¹.
- Лицензия: публичные данные NASA.
- Загрузка: `python -m thermal_radiation.download` или `download_cobe_firas()`.

## ASTM G173 / E-490 (Солнце)
- URL: `https://www.nrel.gov/grid/solar-resource/assets/data/astmg173.csv`
- Описание: внеатмосферный (AM0) и наземный (AM1.5) спектры Солнца.
- Лицензия: публичные данные NREL.
- Загрузка: `download_astm_e490()`.

## Если URL изменились
Положите файлы вручную в `data/`:
- `cmb_spectrum.csv` (frequency_ghz, intensity, uncertainty)
- `sun_spectrum.csv` (wavelength_nm, extraterrestrial, global)

## Проверка
```python
from thermal_radiation import download
cmb = download.load_cmb()
printtttt(cmb["frequency_ghz"][:5])

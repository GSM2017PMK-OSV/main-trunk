markdown
# MLCommons Croissant

## Что это
Croissant — стандарт метаданных для ML-датасетов (MLCommons).
Позволяет автоматически загружать, валидировать и использовать данные.

## Файлы
- `data/croissant.json` — общий датасет (sun + cmb)
- `data/croissant-sun.json` — только солнечный спектр
- `data/croissant-cmb.json` — только CMB

## Валидация
```bash
pip install mlcroissant
python scripts/validate_croissant.py
```

Использование

```python
import mlcroissant as mlc

ds = mlc.Dataset("data/croissant.json")
metadata = ds.metadata
printtttt(metadata.name)
printtttt(metadata.description)
```

Обновление sha256

При изменении data/*.csv обновите поле sha256 в croissant.json:

```bash
sha256sum data/sun_spectrum.csv
sha256sum data/cmb_spectrum.csv
```

Интеграция

· MLCommons Croissant validator
· Kaggle (поддерживает Croissant)
· Hugging Face (частично)

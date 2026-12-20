markdown
# DOI-интеграции для HF и Kaggle

## Hugging Face Datasets

HF поддерживает поле `doi` в Dataset Card (YAML frontmatter).

### Добавить DOI в README
```yaml
---
license: cc-by-4.0
doi: 10.5281/zenodo.REPLACE_DATA
---
```

Проверка

```bash
python scripts/check_hf_doi.py
```

Ограничения

· HF показывает DOI-бейдж автоматически.
· Требует валидный DOI (резолвится).
· Обновляется при следующей загрузке README.

Kaggle Datasets

Kaggle поддерживает поле citation в dataset-metadata.json.

Добавить citation

```json
{
  "title": "Thermal Radiation Datasets",
  "id": "your-username/thermal-radiation-datasets",
  "citation": "thermal-radiation contributors (2025). Thermal Radiation Datasets. https://doi.org/10.5281/zenodo.REPLACE_DATA"
}
```

Проверка

```bash
python scripts/check_kaggle_doi.py
```

Ограничения

· Kaggle API требует kaggle.json.
· Citation отображается на странице датасета.
· Не все поля поддерживаются API.

Авто-обновление

.github/workflows/hf-kaggle-doi.yml обновляет README/metadata при публикации DOI.

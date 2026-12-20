# Zenodo Data DOI

Отдельный DOI для набора данных (`data/*.csv`).

## Зачем отдельный DOI
- Цитирование данных отдельно от кода.
- DataCite требует отдельной регистрации.
- Удобно для пользователей, которым нужны только данные.

## Как получить
1. Создать GitHub Release с тегом `data-v0.8.0`.
2. Zenodo архивирует `data/` (настроить в Zenodo → GitHub).
3. Получить DOI вида `10.5281/zenodo.XXXXXXX`.

## Обновить DOI
```bash
python scripts/update_data_doi.py 10.5281/zenodo.XXXXXXX
Скрипт обновляет:

· datacite/metadata.xml → identifier
· zenodo-data/.zenodo.json → related_identifiers[0].identifier
· data/schema.org.jsonld → citation
· data/datapackage.json → homepage
· data/croissant.json → citeAs
· README.md → бейдж Data DOI

# DataCite

## Что это
DataCite — глобальный консорциум регистрации DOI для данных, ПО, образцов.

## Файл
`datacite/metadata.xml` — DataCite 4.5 XML.

## Регистрация
1. Создать аккаунт в [DataCite](https://datacite.org/) или использовать
   Zenodo (автоматическая регистрация).
2. При публикации датасета на Zenodo — DataCite DOI создаётся автоматически.
3. Обновить `datacite/metadata.xml` через `scripts/update_data_doi.py`.

## Валидация
```bash
pip install xmlschema
xmllint --noout --schema http://schema.datacite.org/meta/kernel-4.5/metadata.xsd datacite/metadata.xml

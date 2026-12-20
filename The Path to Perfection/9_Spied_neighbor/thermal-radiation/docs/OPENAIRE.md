# OpenAIRE

## Что это
OpenAIRE — европейский агрегатор research outputs.

## Файл
`openaire/metadata.xml` — OpenAIRE 4.0 XML.

## Индексация
Автоматическая через Zenodo/DataCite. Проверить:
[OpenAIRE Explore](https://explore.openaire.eu/).

## Генерация
```bash
python scripts/build_openaire.py
```

Валидация

```bash
xmllint --noout --schema http://schema.datacite.org/meta/kernel-4.5/metadata.xsd openaire/metadata.xml

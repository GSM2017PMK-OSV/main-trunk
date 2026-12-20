# OpenAIRE

OpenAIRE — европейский агрегатор research outputs (публикации, данные, ПО).

## Что внутри
- `metadata.xml` — OpenAIRE 4.0 XML (совместим с DataCite 4.5).

## Регистрация
1. Опубликовать датасет на Zenodo (получить DOI).
2. OpenAIRE автоматически индексирует Zenodo (через DataCite).
3. Проверить запись в [OpenAIRE Explore](https://explore.openaire.eu/).

## Валидация
```bash
xmllint --noout --schema http://schema.datacite.org/meta/kernel-4.5/metadata.xsd openaire/metadata.xml

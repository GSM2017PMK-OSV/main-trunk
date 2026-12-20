# Google Dataset Search

## Что это
Google Dataset Search индексирует JSON-LD (Schema.org Dataset) на веб-страницах.

## Файл
`data/schema.org.jsonld` — метаданные.

## Как индексироваться
1. Опубликовать на GitHub Pages (HTML с `<script type="application/ld+json">`).
2. Проверить через [Rich Results Test](https://search.google.com/test/rich-results).
3. Подождать 1–4 недели.

## Валидация
```bash
python google-dataset-search/validate.py data/schema.org.jsonld
```

HTML

```html
<script type="application/ld+json">
{
  "@context": "https://schema.org/",
  "@type": "Dataset",
  ...
}
</script>
```

```

---

## 🧪 Полная проверка

```bash
# 1. DataCite
pip install xmlschema lxml
xmllint --noout datacite/metadata.xml
pytest tests/test_datacite.py -v

# 2. OpenAIRE
python scripts/build_openaire.py
xmllint --noout openaire/metadata.xml
pytest tests/test_openaire.py -v

# 3. Google Dataset Search
python google-dataset-search/validate.py data/schema.org.jsonld
pytest tests/test_google_dataset_search.py -v

# 4. Binder
chmod +x binder/postBuild
test -f binder/requirements.txt

# 5. Обновление DOI данных
python scripts/update_data_doi.py 10.5281/zenodo.1234567

# 6. CI
git add . && git commit -m "feat: add DataCite, Binder, OpenAIRE, Google Dataset Search"
git push

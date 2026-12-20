# Google Dataset Search

Google Dataset Search индексирует JSON-LD (Schema.org Dataset) на веб-страницах.

## Что внутри
- `validate.py` — валидация JSON-LD.
- `data/schema.org.jsonld` — метаданные.

HTML-вставка

```html
<script type="application/ld+json">
  <!-- содержимое schema.org.jsonld -->
</script>
```

Проверка

· Google Rich Results Test
· Schema.org Validator
· Google Dataset Search
## Как индексироваться
1. Опубликовать `schema.org.jsonld` на веб-странице (GitHub Pages).
2. Добавить `<script type="application/ld+json">` в HTML.
3. Проверить через [Rich Results Test](https://search.google.com/test/rich-results).
4. Подождать 1–4 недели для индексации.

## Валидация
```bash
python google-dataset-search/validate.py data/schema.org.jsonld

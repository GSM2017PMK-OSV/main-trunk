markdown
# Crossref API

## Зачем
Crossref — реестр DOI для научных публикаций (статьи, книги, материалы конференций).
DataCite — для данных и ПО. Вместе они покрывают почти все DOI.

## Проверка
```bash
python scripts/check_crossref.py 10.1002/andp.19013090310
```

Что возвращает

· title — название.
· type — тип (journal-article, book-chapter, ...).
· publisher — издатель.
· year — год.
· authors — авторы.

Ограничения

· Crossref не содержит DataCite DOI (данные/ПО).
· Требуется User-Agent с email (polite pool).
· Лимит: 50 запросов/сек.

Интеграция

Используется для проверки цитирования статей (Planck 1901, Wien 1896, Rayleigh 1900).

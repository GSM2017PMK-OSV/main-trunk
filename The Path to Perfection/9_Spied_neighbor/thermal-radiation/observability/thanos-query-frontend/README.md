# Thanos Query Frontend

Кэш + split запросов для Thanos Query.

## Компоненты
- **Query Frontend** — кэш, split.
- **Query** — PromQL.
- **Store** — чтение из S3.
- **Memcached** — кэш.

## Split
Запросы разбиваются по `2h` интервалам.

## Cache
INMEMORY / Memcached / Redis.

## UI
http://localhost:10912

## Преимущества
- Ускоряет запросы.
- Снижает нагрузку на Store.
- Экономит RAM.

## Ограничения
- Кэш в памяти (INMEMORY).
- Memcached — для production.
- Split по 2h — для длинных диапазонов.

markdown
# Upptime

## Что это
Upptime — GitHub-native statuspage: мониторинг через GitHub Actions,
страница статуса на GitHub Pages. Бесплатно для публичных репозиториев.

## Файлы
- `.upptimerc.yml` — конфигурация.
- `.github/workflows/upptime.yml` — workflow.

## Репозиторий statuspage
Upptime требует **отдельный** репозиторий `your-org/thermal-radiation-status`.
Workflow копируется туда.

## Запуск
1. Создать репозиторий `thermal-radiation-status`.
2. Скопировать `.upptimerc.yml` и `.github/workflows/upptime.yml`.
3. Включить GitHub Pages (branch: `gh-pages`).
4. Включить Actions с правами `contents: write`.

## URL
```

https://your-org.github.io/thermal-radiation-status/

```

## Ограничения
- Каждые 5 минут — 288 запусков/день. Лимит Actions: 2000 мин/мес.
- Для экономии — интервал 10–15 минут.
- Требует `GH_PAT` для коммитов.

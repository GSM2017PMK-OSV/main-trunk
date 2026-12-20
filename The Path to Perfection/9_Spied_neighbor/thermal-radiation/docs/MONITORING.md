markdown
# Мониторинг индексации

## Что отслеживается
- **OpenAIRE Graph** — наличие DOI кода и данных.
- **Google Dataset Search** — JSON-LD валиден и страница доступна.
- **DOI-редиректы** — Binder, Colab, JupyterLite.

## Расписание
`.github/workflows/monitor-openaire.yml` — каждый понедельник в 6:00 UTC.

## Алерты
- **Slack** — через `SLACK_WEBHOOK`.
- **Telegram** — через `TELEGRAM_TOKEN` + `TELEGRAM_CHAT`.
- **GitHub Issue** — при падении workflow (автоматически).

## Ручной запуск
```bash
python scripts/monitor_openaire.py
python scripts/check_doi_redirects.py
python scripts/check_google_index.py
```

Метрики

· total записей в OpenAIRE Graph.
· Время ответа API.
· Статус DOI-редиректов.

Ограничения

· OpenAIRE API может быть медленным (>10 с).
· Индексация занимает 1–4 недели.
· Google не предоставляет API — только эвристика.

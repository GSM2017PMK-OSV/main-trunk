markdown
# Discord-алерты

## Создание webhook
1. Discord-сервер → Settings → Integrations → Webhooks.
2. New Webhook → скопировать URL.

## Использование
```bash
export DISCORD_WEBHOOK="https://discord.com/api/webhooks/..."
python scripts/notify_discord.py "Тест"
python scripts/notify_discord.py "Алерт" --title "OpenAIRE"
```

В CI

.github/workflows/discord-alerts.yml — при падении мониторинга.

Секрет: DISCORD_WEBHOOK.

Интеграция с monitor_openaire.py

```python
import notify_discord
notify_discord.send(os.environ["DISCORD_WEBHOOK"], "⚠ OpenAIRE: DOI не найден")
```

Ограничения

· Webhook-URL — секрет, не коммитить.
· Лимит: ~30 сообщений/минуту.
· Не для критических алертов (используйте PagerDuty/Opsgenie).

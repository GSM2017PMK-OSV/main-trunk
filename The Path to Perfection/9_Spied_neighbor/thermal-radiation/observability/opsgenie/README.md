# Opsgenie

On-call платформа от Atlassian (альтернатива PagerDuty).

## Команды
- thermal-radiation (3 инженера + manager).

## Расписания
- Primary: 1 неделя, 3 инженера.

## Эскалации
1. 5 минут → primary.
2. 15 минут → manager.

## Интеграции
- Prometheus (incoming).
- Grafana.

## Уведомления
Email, SMS, Slack, iOS, Android.

## Переменные окружения
- `OPSGENIE_API_KEY`.
- `SLACK_WEBHOOK`.

## Бесплатный тариф
- 5 пользователей.
- 1 integration.
- 1 schedule.

## Ограничения
- Платно для больших команд.
- Требует настройки в Opsgenie UI.
- Меньше интеграций, чем PagerDuty.

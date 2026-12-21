# PagerDuty

On-call платформа: эскалация, расписания, уведомления.

## Сервисы
- **critical** — P0 алерты (APIDown, SLO breach).
- **slo** — SLO breach.

## Расписания
- Primary: 1 неделя, 3 инженера.
- Secondary: 1 неделя, 2 инженера.

## Эскалация
1. 5 минут → primary.
2. 15 минут → secondary.
3. 30 минут → manager.

## Уведомления
Email, SMS, Slack, push (мобильное приложение).

## Переменные окружения
- `PAGERDUTY_SERVICE_KEY`.
- `PAGERDUTY_SLO_KEY`.

## Бесплатный тариф
- 5 пользователей.
- 1 escalation policy.
- 1 schedule.

## Ограничения
- Платно для больших команд.
- Требует настройки в PagerDuty UI.

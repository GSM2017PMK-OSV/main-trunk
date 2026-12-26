# 🔨 Nail Puller (Гвоздодёр)

Workflow для выдирания битых файлов («гвоздей») из репозитория
и направления их энергии на рабочие процессы.

## Быстрый старт
1. Скопируй все файлы в репозиторий.
2. Убедись, что `.github/workflows/nail-puller.yml` лежит на `main`.
3. Запусти: Actions → Nail Puller → Run workflow → mode: full.

## Триггеры
- **Кнопка:** `workflow_dispatch`
- **Авто:** `schedule: */28 * * * *` (минуты 0, 28, 56)
- **Вручную:** через API `workflow_dispatch`

## Что делает
1. Сканирует репо на гвозди.
2. Выдирает в `_nails/`.
3. Направляет энергию на рабочие workflow.
4. Переплавляет в `_furnace/` и генерирует `jewelry.json`.
5. AI-мама генерирует отчёт `jewelry_report.md` и игрушку `toy.json`.
6. Patch Pilot пытается починить выдернутые гвозди.
7. Визуализация `jewelry_chart.svg` и дашборд `dashboard.html`.
8. Telegram-уведомление (если заданы секреты).

## Workflow-цепочка

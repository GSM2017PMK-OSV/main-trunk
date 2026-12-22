markdown
# OpenReplay (минимальный стек)

Open-source session replay + error monitoring. Self-hosted.

## Требования
- **2 vCPU, 8 GB RAM, 50 GB storage** (x86) [citation:3][citation:15]
- Ubuntu 20.04+ / 24.04 LTS
- Домен + HTTPS (обязательно для трекера) [citation:3]

## Запуск (Docker Compose)
```bash
cd observability/openreplay
cp common.env.example common.env
docker compose up -d
```

UI

http://localhost:9000

Регистрация

1. Открыть http://localhost:9000/signup
2. Создать аккаунт (email с реальным доменом, .local отклоняется) 
3. Первый signup создаёт tenant и проект по умолчанию.

Захват сессии

1. Открыть http://localhost:9000/testpage/
2. Взаимодействовать с UI.
3. Закрыть вкладку (сессия завершается после остановки трекера).
4. Подождать ~2.5 мин для обработки.
5. В UI открыть сессию и воспроизвести.

Same-origin ingest

Трекер отправляет данные на /ingest того же origin — CORS не требуется .

Production

· Использовать openreplay -i DOMAIN_NAME для установки с HTTPS .
· Let's Encrypt через certmanager.sh.
· ssl-redirect: true в vars.yaml.

Ограничения

· Hobby deployment: ≤10K сессий/мес.
· Не для high-traffic.
· Требует HTTPS для трекера.

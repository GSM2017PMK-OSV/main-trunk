markdown
# OpenReplay

## Что это
Open-source session replay + error monitoring (self-hosted).

## Требования
- **2 vCPU, 8 GB RAM, 50 GB storage** (x86) [citation:3][citation:15]
- Ubuntu 20.04+ / 24.04 LTS
- Домен + HTTPS (обязательно) [citation:3]

## Запуск
```bash
cd observability/openreplay
cp common.env.example common.env
docker compose up -d
```

UI

http://localhost:9000

Same-origin ingest

Трекер → /ingest на том же origin → CORS не нужен .

Production

```bash
openreplay -i DOMAIN_NAME
```

Let's Encrypt через certmanager.sh.

Ограничения

· Hobby: ≤10K сессий/мес.
· Не для high-traffic.

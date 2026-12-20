markdown
# Elastic APM

Self-hosted APM от Elastic (входит в Elastic Stack).

## Установка
```bash
pip install elastic-apm
```

Интеграция

```python
from elasticapm.contrib.starlette import make_apm_client, ElasticAPM

apm = make_apm_client({
    "SERVICE_NAME": "thermal-radiation",
    "SERVER_URL": "http://localhost:8200",
})
app.add_middleware(ElasticAPM, client=apm)
```

Запуск

```bash
cd observability/elastic-apm
docker run -d --name apm-server \
  -p 8200:8200 \
  -v $(pwd)/apm-server.yml:/usr/share/apm-server/apm-server.yml \
  docker.elastic.co/apm/apm-server:latest
```

Kibana UI

http://localhost:5601 → APM

Free tier

· 7 дней retention (basic license).
· Self-hosted — бесплатно.

Ограничения

· Тяжёлый стек (Elasticsearch + Kibana + APM).
· Требует ресурсов.

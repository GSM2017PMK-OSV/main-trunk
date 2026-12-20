# Elastic APM

## Что это
Self-hosted APM от Elastic (входит в Elastic Stack).

## Интеграция
```python
from elasticapm.contrib.starlette import make_apm_client, ElasticAPM
apm = make_apm_client({
    "SERVICE_NAME": "thermal-radiation",
    "SERVER_URL": "http://localhost:8200",
})
app.add_middleware(ElasticAPM, client=apm)
```

Преимущества

· Self-hosted.
· Бесплатно.
· Интеграция с Kibana.

Ограничения

· Тяжёлый стек.
· Требует ресурсов.

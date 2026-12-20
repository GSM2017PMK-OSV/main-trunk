# Datadog

## Что это
APM-платформа: метрики, трейсы, логи, мониторинг.

## Файл
`observability/datadog/datadog.yaml`

## Установка агента
```bash
DD_API_KEY=<your-key> DD_SITE="datadoghq.com" \
  bash -c "$(curl -L https://s3.amazonaws.com/dd-agent/scripts/install_script.sh)"
```

Интеграция

· OTLP gRPC на 4317.
· Логи — через агент.
· APM — через dd-trace-py.

Альтернативы

· New Relic.
· Elastic APM.
· Honeycomb.
· Grafana Cloud.

Ограничения

· Платно ($$$).
· Free tier: 14 дней.
· Требует API-ключ.

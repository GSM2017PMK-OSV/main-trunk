# Grafana Faro

## Что это
Frontend observability SDK (Web Vitals, ошибки, трейсы).

## Приватность (CNIL)
- Загружать SDK **только после согласия**[citation:10].
- Non-persistent sessions (sessionStorage) по умолчанию[citation:10].
- Persistent sessions — макс. 16 минут по умолчанию[citation:10].

## Интеграция
```javascript
initializeFaro({
  url: 'YOUR_GRAFANA_CLOUD_FARO_URL',
  app: { name: 'thermal-radiation-web' },
  instrumentations: [...getWebInstrumentations()],
});
Ограничения

· Требует Grafana Cloud.
· Не для self-hosted.

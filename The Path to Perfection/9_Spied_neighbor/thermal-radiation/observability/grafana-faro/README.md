markdown
# Grafana Faro (Frontend Observability)

Web SDK для сбора метрик, логов, ошибок и трейсов из браузера.

## Установка
```bash
npm i @grafana/faro-web-sdk @grafana/faro-web-tracing
```

Инициализация (React/Next.js)

```javascript
import { initializeFaro, getWebInstrumentations } from '@grafana/faro-web-sdk';

initializeFaro({
  url: 'YOUR_GRAFANA_CLOUD_FARO_URL',
  app: { name: 'thermal-radiation-web', version: '0.8.0' },
  instrumentations: [...getWebInstrumentations()],
});
```

Приватность (CNIL)

· Загружать SDK только после согласия пользователя.
· Non-persistent sessions (sessionStorage) по умолчанию.
· Persistent sessions — макс. 16 минут по умолчанию (настраивается).

Что собирает

· Web Vitals (LCP, FID, CLS).
· Ошибки JS.
· Console logs.
· Трейсы (через faro-web-tracing).

Интеграция с Grafana Cloud

Данные попадают в Frontend Observability dashboard автоматически.

Ограничения

· Требует Grafana Cloud (free tier доступен).
· Не для self-hosted (Faro → Grafana Cloud).

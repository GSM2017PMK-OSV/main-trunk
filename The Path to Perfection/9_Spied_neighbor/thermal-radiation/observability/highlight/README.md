markdown
# Highlight.io

Open-source session replay + error monitoring.

## Запуск
```bash
cd observability/highlight && docker compose up -d
```

UI

http://localhost:3000

Ограничения

· Hobby deployment: ≤10K сессий/мес, ≤50K ошибок/мес.
· Не для production-нагрузок.
· Для enterprise — отдельный deployment.

Интеграция

JS SDK:

```javascript
import { H } from "highlight.run";
H.init("your-project-id", {
  environment: "production",
  version: "0.8.0",
});

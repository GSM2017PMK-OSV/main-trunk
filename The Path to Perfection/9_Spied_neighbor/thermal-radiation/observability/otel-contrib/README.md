markdown
# OpenTelemetry Collector Contrib

Расширенный коллектор с 8 процессорами.

## Процессоры
1. **memory_limiter** — защита от OOM.
2. **batch** — агрегация.
3. **resource** — обогащение service.*.
4. **attributes** — обогащение/удаление атрибутов.
5. **filter** — фильтрация шумных спанов (health, metrics, favicon).
6. **transform** — вычисление peak_nm из T.
7. **tail_sampling** — умное сэмплирование:
   - 100% ошибок.
   - 100% медленных (>1 с).
   - 100% inverse-запросов.
   - 10% остальных.
8. **attributes/cleanup** — удаление PII (IP, User-Agent).

## Экспортёры
- Jaeger, Tempo (трейсы).
- Prometheus (метрики).
- Loki (логи).
- Spanmetrics (RED metrics из трейсов).

## Расширения
- `health_check` — /healthz на 13133.
- `pprof` — профили на 1777.
- `zpages` — отладка на 55679.
- `file_storage` — персистентность для tail_sampling.

## Запуск
```bash
docker run --rm -p 4317:4317 -p 4318:4318 -p 8889:8889 \
  -v $(pwd)/observability/otel-contrib:/etc/otelcol-contrib \
  otel/opentelemetry-collector-contrib:latest \
  --config=/etc/otelcol-contrib/collector.yml
```

Проверка

· Health: http://localhost:13133/healthz
· zPages: http://localhost:55679/debug/servicez
· pprof: http://localhost:1777/debug/pprof/

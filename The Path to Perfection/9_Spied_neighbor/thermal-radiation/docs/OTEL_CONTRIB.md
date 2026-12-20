# OpenTelemetry Collector Contrib

## Процессоры (8)
1. memory_limiter — защита от OOM.
2. batch — агрегация.
3. resource — service.*.
4. attributes — обогащение.
5. filter — фильтрация шумных спанов.
6. transform — вычисление peak_nm.
7. tail_sampling — 100% ошибок + 100% медленных + 10% остальных.
8. attributes/cleanup — удаление PII.

## Экспортёры
Jaeger, Tempo, Prometheus, Loki, spanmetrics, debug.

## Расширения
health_check (13133), pprof (1777), zpages (55679), file_storage.

markdown
# Pyroscope (Continuous Profiling)

Непрерывное профилирование CPU/памяти в production.

## Запуск
```bash
cd observability/pyroscope && docker compose up -d
```

UI

http://localhost:4040

Интеграция (Python)

```python
import pyroscope

pyroscope.configure(
    application_name="thermal-radiation",
    server_address="http://localhost:4040",
    oncpu=True,
    gil_only=True,
)
```

Что даёт

· CPU-флеймграфы.
· Поиск hotspots без воспроизведения.
· Корреляция с трейсами (Tempo → Pyroscope).

Ограничения

· Filesystem storage — для dev.
· Для production — S3/GCS.
· Retention 7 дней (настраивается).

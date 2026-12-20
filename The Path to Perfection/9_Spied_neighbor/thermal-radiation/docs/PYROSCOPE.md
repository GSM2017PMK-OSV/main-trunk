markdown
# Pyroscope

## Что это
Continuous profiling (CPU, память) для production.

## Интеграция
```python
import pyroscope
pyroscope.configure(
    application_name="thermal-radiation",
    server_address="http://localhost:4040",
)
```

Корреляция с трейсами

Tempo → Pyroscope: клик по спану → флеймграф.

Ограничения

· Filesystem storage — dev.
· Retention 7 дней.

markdown
# Parca (Continuous Profiling)

Always-on sampling profiler через eBPF. Низкий overhead (<1%) [citation:4].

## Требования
- Linux kernel **5.3+ with BTF** [citation:5]
- Privileged access (eBPF)

## Запуск
```bash
cd observability/parca && docker compose up -d
```

UI

http://localhost:7070

Что даёт

· CPU-флеймграфы.
· Поиск hotspots в production.
· Корреляция с трейсами (Tempo → Parca).

Архитектура

· Parca Server (7070) — агрегация, UI, storage.
· Parca Agent (7071) — eBPF-сэмплирование на каждой ноде.

Сэмплирование

19 samples/sec/core, только stack addresses в eBPF maps .

Ограничения

· Только Linux.
· Требует privileged.
· Filesystem storage — для dev.

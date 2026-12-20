# Parca

## Что это
Continuous profiling через eBPF. Overhead <1% [citation:4].

## Требования
- Linux kernel 5.3+ with BTF [citation:5]
- Privileged access

## Запуск
```bash
cd observability/parca && docker compose up -d
```

UI

http://localhost:7070

Сэмплирование

19 samples/sec/core, только stack addresses .

Ограничения

· Только Linux.
· Filesystem storage — dev.

# DeepFlow

全栈 observability [citation:4].

## Требования
- Linux kernel 4.14+ [citation:10]
- Root
- kptr_restrict != 2 [citation:4]

## Запуск
```bash
cd observability/deepflow && docker compose up -d
```

UI

http://localhost:20416

Ограничения

· Требует root.
· Некоторые ядра не поддерживают AutoTracing .

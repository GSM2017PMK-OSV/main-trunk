# Native Bare-Metal Layer

Реальный C/ASM-код для голого железа. **Не** production-ready, но
демонстрирует принципы:

- `tinyc_vm.c` — интерпретатор подмножества C с горячим переключением банков;
- `hmac_sha256.c` — HMAC-SHA256 без зависимостей;
- `e1000.c` — драйвер Intel 82540EM (raw Ethernet);
- `boot.S` + `boot.ld` — точка входа x86-64, long mode.

## Сборка

```bash
make -C native          # артефакты в native/build/
make -C native test     # unit-тесты на хосте

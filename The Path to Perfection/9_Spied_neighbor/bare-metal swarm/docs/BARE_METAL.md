# Bare-Metal Layer: как это работает без ОС

## 1. Загрузка (UEFI → код)

`native/boot.S` — точка входа x86-64, вызывается из UEFI-приложения.
Настраивает GDT, IDT, страничные таблицы (identity mapping первых 4 ГБ),
переключается в long mode и передаёт управление в `kmain`.

## 2. Драйвер e1000 (Intel 82540EM)

`native/e1000.c` — минимальный драйвер:
- MMIO-регистры (BAR0) мапятся напрямую;
- Ring buffers RX/TX в физической памяти;
- Прерывания отключены, используется polling (latency < 1 мкс);
- Кадры Ethernet формируются вручную (без стека TCP/IP).

## 3. HMAC-SHA256

`native/hmac_sha256.c` — реализация без зависимостей:
- SHA-256 (FIPS 180-4);
- HMAC (RFC 2104);
- Ключи — 32 байта, хранятся в отдельной странице (read-only).

## 4. Tiny C VM

`native/tinyc_vm.c` — интерпретатор подмножества C:
- Целочисленная арифметика (int32/int64);
- Операторы: `+ - * / % < > == != && || ?:`;
- Функции: один аргумент, один возврат;
- Память: статический буфер 64 КБ, без malloc.

Предназначен для **горячего патчинга** кода в ОЗУ:
- Банк A — активный код;
- Банк B — патч;
- Переключение — один атомарный store указателя.

## 5. Сборка

```bash
make -C native          # собирает tinyc_vm, e1000, hmac, boot
make -C native test     # запускает unit-тесты на хосте

Артефакты:

· native/build/boot.bin — загрузочный образ (для QEMU/реального железа);
· native/build/libtinyc.a — статическая библиотека VM;
· native/build/test_tinyc — тесты VM на хосте.

6. Запуск в QEMU

```bash
qemu-system-x86_64 \
  -bios OVMF.fd \
  -drive format=raw,file=native/build/boot.bin \
  -netdev user,id=n0 -device e1000,netdev=n0 \
  -m 4G -smp 4 -nographic
```

7. Ограничения

· Нет планировщика — cooperative multitasking через прерывания таймера;
· Нет защиты памяти между задачами — один адресный простор;
· Нет файловой системы — код и данные вшиты в образ;
· Нет TCP/IP — только raw Ethernet + HMAC.

Это не замена Linux. Это демонстрация: сколько латентности
можно убрать, если убрать всё лишнее.

```

---

## `native/Makefile`

```makefile
CC      ?= gcc
LD      ?= ld
AS      ?= as
CFLAGS  ?= -O2 -Wall -Wextra -std=c11 -fno-stack-protector -fno-pic
LDFLAGS ?=

BUILD   := build
OBJS    := $(BUILD)/tinyc_vm.o $(BUILD)/hmac_sha256.o $(BUILD)/e1000.o
TESTS   := $(BUILD)/test_tinyc $(BUILD)/test_hmac

.PHONY: all test clean

all: $(OBJS) $(BUILD)/boot.bin

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: %.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/boot.bin: boot.S boot.ld | $(BUILD)
	$(AS) --64 -o $(BUILD)/boot.o boot.S
	$(LD) -T boot.ld -o $(BUILD)/boot.elf $(BUILD)/boot.o
	objcopy -O binary $(BUILD)/boot.elf $(BUILD)/boot.bin

$(BUILD)/test_tinyc: $(BUILD)/tinyc_vm.o tests/test_tinyc.c | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@

$(BUILD)/test_hmac: $(BUILD)/hmac_sha256.o tests/test_hmac.c | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@

test: $(TESTS)
	$(BUILD)/test_tinyc
	$(BUILD)/test_hmac

clean:
	rm -rf $(BUILD)

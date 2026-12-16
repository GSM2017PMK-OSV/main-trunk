#ifndef TINYC_VM_H
#define TINYC_VM_H

#include <stdint.h>
#include <stddef.h>

#define TINYC_BANK_SIZE 65536

typedef struct {
    uint8_t code[TINYC_BANK_SIZE];
    size_t  code_len;
    int64_t stack[256];
    size_t  sp;
    int64_t regs[8];
} tinyc_vm_t;

/* Инициализация VM из байткода */
int tinyc_init(tinyc_vm_t *vm, const uint8_t *code, size_t len);

/* Запуск: один аргумент x, возвращает результат в out */
int tinyc_run(tinyc_vm_t *vm, int64_t x, int64_t *out);

/* Горячее переключение банка: атомарный store указателя */
typedef struct {
    tinyc_vm_t bank_a;
    tinyc_vm_t bank_b;
    tinyc_vm_t * volatile active;
} tinyc_hotswap_t;

void tinyc_hotswap_init(tinyc_hotswap_t *hs, const uint8_t *code_a, size_t len_a);
int  tinyc_hotswap_load_b(tinyc_hotswap_t *hs, const uint8_t *code_b, size_t len_b);
void tinyc_hotswap_commit(tinyc_hotswap_t *hs);  /* A -> B, атомарно */
int  tinyc_hotswap_run(tinyc_hotswap_t *hs, int64_t x, int64_t *out);

#endif

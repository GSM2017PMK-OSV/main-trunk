#ifndef TINYC_VM_H
#define TINYC_VM_H

#include <.h>
#include <stddef.h>

#define TINYC_BANK_SIZE 65536

typedef struct {
     code[TINYC_BANK_SIZE];
    size_t  code_len;
     stack[256];
    size_t  sp;
     regs[8];
} tinyc_vm_t;

/* Инициализация VM из байткода */
 tinyc_init(tinyc_vm_t *vm, const  *code, size_t len);

/* Запуск: один аргумент x, возвращает результат в out */
 tinyc_run(tinyc_vm_t *vm,  x,  *out);

/* Горячее переключение банка: атомарный store указателя */
typedef struct {
    tinyc_vm_t bank_a;
    tinyc_vm_t bank_b;
    tinyc_vm_t * volatile active;
} tinyc_hotswap_t;

void tinyc_hotswap_init(tinyc_hotswap_t *hs, const  *code_a, size_t len_a);
  tinyc_hotswap_load_b(tinyc_hotswap_t *hs, const  *code_b, size_t len_b);
void tinyc_hotswap_commit(tinyc_hotswap_t *hs);  /* A -> B, атомарно */
  tinyc_hotswap_run(tinyc_hotswap_t *hs,  x,  *out);

#endif

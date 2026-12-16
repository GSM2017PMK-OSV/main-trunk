#include "tinyc_vm.h"
#include <string.h>

/* Опкоды: минимальный набор для арифметики и ветвлений */
enum {
    OP_NOP      = 0x00,
    OP_PUSH_IMM = 0x01,   /* push imm64 */
    OP_PUSH_X   = 0x02,   /* push x */
    OP_ADD      = 0x03,
    OP_SUB      = 0x04,
    OP_MUL      = 0x05,
    OP_DIV      = 0x06,
    OP_MOD      = 0x07,
    OP_LT       = 0x08,
    OP_EQ       = 0x09,
    OP_JMP      = 0x0A,   /* jmp abs */
    OP_JZ       = 0x0B,   /* jump if zero */
    OP_RET      = 0x0C,
    OP_DUP      = 0x0D,
    OP_SWAP     = 0x0E,
    OP_DROP     = 0x0F,
};

int tinyc_init(tinyc_vm_t *vm, const uint8_t *code, size_t len) {
    if (!vm || !code || len > TINYC_BANK_SIZE) return -1;
    memcpy(vm->code, code, len);
    vm->code_len = len;
    vm->sp = 0;
    memset(vm->regs, 0, sizeof(vm->regs));
    return 0;
}

static inline int push(tinyc_vm_t *vm, int64_t v) {
    if (vm->sp >= 256) return -1;
    vm->stack[vm->sp++] = v;
    return 0;
}

static inline int pop(tinyc_vm_t *vm, int64_t *v) {
    if (vm->sp == 0) return -1;
    *v = vm->stack[--vm->sp];
    return 0;
}

int tinyc_run(tinyc_vm_t *vm, int64_t x, int64_t *out) {
    if (!vm || !out) return -1;
    size_t pc = 0;
    vm->sp = 0;

    while (pc < vm->code_len) {
        uint8_t op = vm->code[pc++];
        int64_t a, b;

        switch (op) {
        case OP_NOP: break;

        case OP_PUSH_IMM: {
            if (pc + 8 > vm->code_len) return -1;
            int64_t imm;
            memcpy(&imm, &vm->code[pc], 8);
            pc += 8;
            if (push(vm, imm) < 0) return -1;
            break;
        }
        case OP_PUSH_X:
            if (push(vm, x) < 0) return -1;
            break;

        case OP_ADD:
            if (pop(vm, &b) < 0 || pop(vm, &a) < 0) return -1;
            if (push(vm, a + b) < 0) return -1;
            break;

        case OP_SUB:
            if (pop(vm, &b) < 0 || pop(vm, &a) < 0) return -1;
            if (push(vm, a - b) < 0) return -1;
            break;

        case OP_MUL:
            if (pop(vm, &b) < 0 || pop(vm, &a) < 0) return -1;
            if (push(vm, a * b) < 0) return -1;
            break;

        case OP_DIV:
            if (pop(vm, &b) < 0 || pop(vm, &a) < 0) return -1;
            if (b == 0) return -2;
            if (push(vm, a / b) < 0) return -1;
            break;

        case OP_MOD:
            if (pop(vm, &b) < 0 || pop(vm, &a) < 0) return -1;
            if (b == 0) return -2;
            if (push(vm, a % b) < 0) return -1;
            break;

        case OP_LT:
            if (pop(vm, &b) < 0 || pop(vm, &a) < 0) return -1;
            if (push(vm, a < b ? 1 : 0) < 0) return -1;
            break;

        case OP_EQ:
            if (pop(vm, &b) < 0 || pop(vm, &a) < 0) return -1;
            if (push(vm, a == b ? 1 : 0) < 0) return -1;
            break;

        case OP_JMP: {
            if (pc + 4 > vm->code_len) return -1;
            uint32_t addr;
            memcpy(&addr, &vm->code[pc], 4);
            pc = addr;
            break;
        }
        case OP_JZ: {
            if (pc + 4 > vm->code_len) return -1;
            uint32_t addr;
            memcpy(&addr, &vm->code[pc], 4);
            pc += 4;
            if (pop(vm, &a) < 0) return -1;
            if (a == 0) pc = addr;
            break;
        }
        case OP_RET:
            if (pop(vm, out) < 0) return -1;
            return 0;

        case OP_DUP:
            if (vm->sp == 0) return -1;
            if (push(vm, vm->stack[vm->sp - 1]) < 0) return -1;
            break;

        case OP_SWAP:
            if (vm->sp < 2) return -1;
            a = vm->stack[vm->sp - 1];
            vm->stack[vm->sp - 1] = vm->stack[vm->sp - 2];
            vm->stack[vm->sp - 2] = a;
            break;

        case OP_DROP:
            if (pop(vm, &a) < 0) return -1;
            break;

        default:
            return -3;
        }
    }
    return -4; /* нет RET */
}

void tinyc_hotswap_init(tinyc_hotswap_t *hs, const uint8_t *code_a, size_t len_a) {
    tinyc_init(&hs->bank_a, code_a, len_a);
    hs->active = &hs->bank_a;
}

int tinyc_hotswap_load_b(tinyc_hotswap_t *hs, const uint8_t *code_b, size_t len_b) {
    return tinyc_init(&hs->bank_b, code_b, len_b);
}

void tinyc_hotswap_commit(tinyc_hotswap_t *hs) {
    /* Атомарный store указателя: единственная инструкция */
    __atomic_store_n(&hs->active, &hs->bank_b, __ATOMIC_RELEASE);
}

int tinyc_hotswap_run(tinyc_hotswap_t *hs, int64_t x, int64_t *out) {
    tinyc_vm_t *vm = __atomic_load_n(&hs->active, __ATOMIC_ACQUIRE);
    return tinyc_run(vm, x, out);
}

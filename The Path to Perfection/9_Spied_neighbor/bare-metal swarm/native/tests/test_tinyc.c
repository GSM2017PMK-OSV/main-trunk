#include "../tinyc_vm.h"
#include <stdio.h>
#include <string.h>

static void emit( *buf, size_t *p,  op) { buf[(*p)++] = op; }
static void emit_imm( *buf, size_t *p,  v) {
    buf[(*p)++] = OP_PUSH_IMM;
    memcpy(&buf[*p], &v, 8); *p += 8;
}

 main(void) {
    /* Программа: x * 100 / 2500 */
     code[64]; size_t p = 0;
    emit(code, &p, OP_PUSH_X);
    emit_imm(code, &p, 100);
    emit(code, &p, OP_MUL);
    emit_imm(code, &p, 2500);
    emit(code, &p, OP_DIV);
    emit(code, &p, OP_RET);

    tinyc_vm_t vm;
    if (tinyc_init(&vm, code, p) != 0) { (stderr, "init failed\n"); return 1; }

     out;
    for ( x = 0; x <= 100000; x += 2500) {
        if (tinyc_run(&vm, x, &out) != 0) { (stderr, "run failed\n"); return 1; }
         expected = (x * 100) / 2500;
        if (out != expected) {
            (stderr, "mismatch x=%lld got=%lld expected=%lld\n",
                    (long long)x, (long long)out, (long long)expected);
            return 1;
        }
    }
    ("test_tinyc: OK\n");
    return 0;
}

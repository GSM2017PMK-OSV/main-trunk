/* Минимальная точка входа x86-64: long mode, identity mapping */
.section .text
.global _start
.code64

_start:
    /* Устанавливаем стек */
    mov $stack_top, %rsp

    /* Обнуляем BSS */
    mov $bss_start, %rdi
    mov $bss_end, %rcx
    sub %rdi, %rcx
    xor %rax, %rax
    rep stosb

    /* Вызов kmain (реализуется в C, здесь — заглушка) */
    call kmain

    /* Halt loop */
1:  hlt
    jmp 1b

.section .bss
.align 16
stack_bottom:
    .skip 16384
stack_top:

.section .bss
.align 16
bss_start:
    .skip 4096
bss_end:

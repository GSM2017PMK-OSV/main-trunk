.section .text
.code64
.globl efi_main

efi_main:
    /* Сигнатура UEFI: (ImageHandle, SystemTable) */
    /* rdi = ImageHandle, rsi = SystemTable */
    /* Сохраняем SystemTable для будущих вызовов */
    mov %rsi, %r12

    /* Бесконечный цикл — доказательство загрузки */
1:  jmp 1b

OUTPUT_FORMAT("elf64-x86-64")
ENTRY(efi_main)
SECTIONS {
    . = 0x1000;
    .text : { *(.text) }
    .data : { *(.data) }
    .bss  : { *(.bss COMMON) }
    .reloc : { *(.reloc) }
}

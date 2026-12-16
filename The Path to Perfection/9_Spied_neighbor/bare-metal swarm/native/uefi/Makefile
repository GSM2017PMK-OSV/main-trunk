CC      ?= gcc
AS      ?= as
LD      ?= ld
OBJCOPY ?= objcopy

all: BOOTX64.EFI

boot.o: boot.S
	$(AS) --64 -o $@ $<

boot.pe: boot.o efi.ld
	$(LD) -nostdlib -e efi_main -T efi.ld -o $@ $<

BOOTX64.EFI: boot.pe
	$(OBJCOPY) -j .text -j .data -j .bss -j .reloc \
		--target=efi-app-x86_64 $< $@

run: BOOTX64.EFI
	dd if=/dev/zero of=esp.img bs=1M count=64
	mkfs.vfat esp.img
	mmd -i esp.img ::/EFI
	mmd -i esp.img ::/EFI/BOOT
	mcopy -i esp.img BOOTX64.EFI ::/EFI/BOOT/BOOTX64.EFI
	cp /usr/share/OVMF/OVMF_VARS.fd . 2>/dev/null || true
	qemu-system-x86_64 \
		-drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE.fd \
		-drive if=pflash,format=raw,file=OVMF_VARS.fd \
		-drive format=raw,file=esp.img \
		-net none

clean:
	rm -f *.o *.pe BOOTX64.EFI esp.img OVMF_VARS.fd

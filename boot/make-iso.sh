#!/usr/bin/env bash
# Build a hybrid BIOS + UEFI bootable ISO from a kernel ELF.
#   boot/make-iso.sh <kernel.elf> <out.iso> [kernel-cmdline]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
kernel="$1"
iso="$2"
cmdline="${3:-}"
limine="$(dirname "${iso}")/limine"
root="$(dirname "${iso}")/iso_root"

"${here}/fetch-limine.sh" "${limine}"

rm -rf "${root}"
mkdir -p "${root}/boot/limine" "${root}/EFI/BOOT"
cp "${kernel}" "${root}/boot/aios-kernel.elf"
cp "${here}/limine.conf" "${root}/boot/limine/"
if [[ -n "${cmdline}" ]]; then
  printf '    cmdline: %s\n' "${cmdline}" >>"${root}/boot/limine/limine.conf"
fi
cp "${limine}"/limine-bios.sys "${limine}"/limine-bios-cd.bin "${limine}"/limine-uefi-cd.bin "${root}/boot/limine/"
cp "${limine}/BOOTX64.EFI" "${root}/EFI/BOOT/"

xorriso -as mkisofs -quiet -R -r -J \
  -b boot/limine/limine-bios-cd.bin -no-emul-boot -boot-load-size 4 -boot-info-table -hfsplus \
  -apm-block-size 2048 --efi-boot boot/limine/limine-uefi-cd.bin -efi-boot-part --efi-boot-image \
  --protective-msdos-label "${root}" -o "${iso}"
"${limine}/limine" bios-install "${iso}" 2>/dev/null

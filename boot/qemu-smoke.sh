#!/usr/bin/env bash
# Boot the kernel ISO in QEMU and check its serial output for the expected lines.
# The ISO must be built with the `qemu-exit` kernel command line (boot/make-iso.sh ... qemu-exit),
# so the kernel leaves QEMU through isa-debug-exit: status 33 means success, anything else fails.
#   boot/qemu-smoke.sh <aios.iso> [timeout-seconds]
set -euo pipefail
iso="$1"
limit="${2:-20}"
log="$(dirname "${iso}")/serial.log"

set +e
timeout "${limit}" qemu-system-x86_64 -M q35 -m 256M -cpu max -smp 1 \
  -cdrom "${iso}" -boot d -display none -no-reboot -serial "file:${log}" -monitor none \
  -device isa-debug-exit,iobase=0xf4,iosize=0x04
status=$?
set -e

cat "${log}"
if [[ ${status} -ne 33 ]]; then
  echo "qemu-smoke: QEMU exited with ${status}, expected 33 (kernel success through isa-debug-exit)" >&2
  exit 1
fi
expected=(
  "AIOS kernel: booted by Limine"
  "AIOS kernel: hhdm offset 0x"
  "AIOS kernel: usable memory"
  "AIOS kernel: ready"
)
for line in "${expected[@]}"; do
  if ! grep -qF "${line}" "${log}"; then
    echo "qemu-smoke: missing '${line}'" >&2
    exit 1
  fi
done
echo "qemu-smoke: ok"

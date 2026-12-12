#!/usr/bin/env bash
# Boot the kernel ISO in QEMU and check its serial output for the expected lines.
#   boot/qemu-smoke.sh <aios.iso> [timeout-seconds]
set -euo pipefail
iso="$1"
limit="${2:-20}"
log="$(dirname "${iso}")/serial.log"

set +e
timeout "${limit}" qemu-system-x86_64 -M q35 -m 256M -cpu max -smp 1 \
  -cdrom "${iso}" -boot d -display none -no-reboot -serial "file:${log}" -monitor none
set -e

cat "${log}"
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

#!/usr/bin/env bash
# Boot an ISO in QEMU, then check the exit status and the serial log.
#   boot/qemu-run.sh <aios.iso> <timeout-seconds> <expected-status> [expected-line...]
# An expected line that starts with '!' must NOT appear in the log (the '!' is not matched).
# The ISO must be built with the `qemu-exit` kernel flag so the kernel leaves through isa-debug-exit:
# status 33 is success, 35 is a kernel failure, 124 means QEMU hit the timeout.
set -euo pipefail
iso="$1"
limit="$2"
expected_status="$3"
shift 3
log="${iso%.iso}.serial.log"
# AIOS_DISK names a raw disk image to attach as a modern (virtio 1.x) virtio-blk device. It is
# read-only unless AIOS_DISK_WRITABLE=1: the boot client writes sector 2 of a writable disk.
extra=()
if [ -n "${AIOS_DISK:-}" ]; then
  mode=",readonly=on"
  if [ "${AIOS_DISK_WRITABLE:-0}" = 1 ]; then
    mode=""
  fi
  extra=(-drive "file=${AIOS_DISK},if=none,id=disk0,format=raw${mode}"
         -device virtio-blk-pci,drive=disk0,disable-legacy=on)
fi

set +e
timeout "${limit}" qemu-system-x86_64 -M q35 -m 256M -cpu max -smp 2 \
  -cdrom "${iso}" -boot d -display none -no-reboot -serial "file:${log}" -monitor none \
  -device isa-debug-exit,iobase=0xf4,iosize=0x04 "${extra[@]}"
status=$?
set -e

cat "${log}"
if [[ ${status} -ne ${expected_status} ]]; then
  echo "qemu-run: ${iso}: QEMU exited with ${status}, expected ${expected_status}" >&2
  exit 1
fi
for line in "$@"; do
  if [[ "${line}" == '!'* ]]; then
    if grep -qF -- "${line:1}" "${log}"; then
      echo "qemu-run: ${iso}: unexpected '${line:1}'" >&2
      exit 1
    fi
    continue
  fi
  if ! grep -qF -- "${line}" "${log}"; then
    echo "qemu-run: ${iso}: missing '${line}'" >&2
    exit 1
  fi
done
echo "qemu-run: ${iso}: ok"

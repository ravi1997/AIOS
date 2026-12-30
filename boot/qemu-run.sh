#!/usr/bin/env bash
# Boot an ISO in QEMU, then check the exit status and the serial log.
#   boot/qemu-run.sh <aios.iso> <timeout-seconds> <expected-status> [expected-line...]
# An expected line that starts with '!' must NOT appear in the log (the '!' is not matched).
# AIOS_SENDKEYS="<line>|<key> <key>..." types the keys (QEMU key names) once <line> is in the log.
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

# AIOS_NVME names a raw image to attach, read-only, as namespace 1 of an NVMe controller.
if [ -n "${AIOS_NVME:-}" ]; then
  extra+=(-drive "file=${AIOS_NVME},if=none,id=nvm0,format=raw,readonly=on"
          -device nvme,serial=aios-nvme0,drive=nvm0)
fi

monitor=(-monitor none)
typist=""
rm -f "${log}"
if [ -n "${AIOS_SENDKEYS:-}" ]; then
  sock="${iso%.iso}.monitor.sock"
  rm -f "${sock}"
  monitor=(-monitor "unix:${sock},server=on,wait=off")
  read -r -a keys <<<"${AIOS_SENDKEYS#*|}"
  "$(dirname "$0")/sendkeys.py" "${sock}" "${log}" "${limit}" "${AIOS_SENDKEYS%%|*}" "${keys[@]}" &
  typist=$!
fi

set +e
timeout "${limit}" qemu-system-x86_64 -M q35 -m 256M -cpu max -smp 2 \
  -cdrom "${iso}" -boot d -display none -no-reboot -serial "file:${log}" "${monitor[@]}" \
  -device isa-debug-exit,iobase=0xf4,iosize=0x04 "${extra[@]}"
status=$?
typed=0
if [ -n "${typist}" ]; then
  wait "${typist}"
  typed=$?
fi
set -e

if [[ ${typed} -ne 0 ]]; then
  cat "${log}"
  echo "qemu-run: ${iso}: could not type the keys" >&2
  exit 1
fi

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

#!/usr/bin/env bash
# Boot the kernel once per scenario in QEMU and check each run's status and serial output.
#   boot/kernel-tests.sh <kernel.elf> <out-dir> [timeout-seconds]
# Each scenario is a kernel command line. `selftest-*` flags make the kernel provoke a CPU exception.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
kernel="$1"
out="$2"
limit="${3:-60}"
mkdir -p "${out}"

run() {
  local name="$1" cmdline="$2"
  shift 2
  "${here}/make-iso.sh" "${kernel}" "${out}/${name}.iso" "${cmdline}" >/dev/null 2>&1
  echo "== kernel test: ${name} (${cmdline})"
  "${here}/qemu-run.sh" "${out}/${name}.iso" "${limit}" "$@"
}

run boot "qemu-exit" 33 \
  "AIOS kernel: booted by Limine" "AIOS kernel: hhdm offset 0x" "AIOS kernel: usable memory" \
  "AIOS kernel: descriptor tables loaded" "AIOS kernel: C++ runtime ok (throw, catch, RTTI)" \
  "AIOS kernel: ready"

run breakpoint "qemu-exit selftest-int3" 33 \
  "AIOS kernel: trap #BP (vector 3)" "AIOS kernel: selftest resumed after #BP" "AIOS kernel: ready"

run invalid-opcode "qemu-exit selftest-ud2" 35 \
  "AIOS kernel: fatal #UD (vector 6)" "rip 0xffffffff8" "AIOS kernel: halted"

run page-fault "qemu-exit selftest-pf" 35 \
  "AIOS kernel: fatal #PF (vector 14)" "cr2 0x0000000000000010" "error 0x0000000000000002"

run uncaught-exception "qemu-exit selftest-uncaught" 35 \
  "AIOS kernel: terminate called" "AIOS kernel: halted"

echo "kernel-tests: all scenarios passed"

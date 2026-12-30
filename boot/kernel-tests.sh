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
# A 1 MiB disk: the virtio-blk driver domain prints sector 0 and serves sector 1 to a client, which
# writes sector 2 through it (checked in the image after the boot scenario). This fresh image is the
# only disk the tests attach writable.
export AIOS_DISK="${out}/disk.img"
export AIOS_DISK_WRITABLE=1
printf 'AIOS disk: sector 0 read by an unprivileged driver\n' >"${AIOS_DISK}"
truncate -s 1M "${AIOS_DISK}"
printf 'AIOS disk: sector 1 served over IPC\n' | dd of="${AIOS_DISK}" bs=512 seek=1 conv=notrunc status=none

run() {
  run_image "${kernel}" "$@"
}

run_image() {
  local image="$1" name="$2" cmdline="$3"
  shift 3
  if ! "${here}/make-iso.sh" "${image}" "${out}/${name}.iso" "${cmdline}" >"${out}/${name}.iso.log" 2>&1; then
    echo "kernel-tests: building ${name}.iso failed:" >&2
    cat "${out}/${name}.iso.log" >&2
    exit 1
  fi
  echo "== kernel test: ${name} (${cmdline})"
  "${here}/qemu-run.sh" "${out}/${name}.iso" "${limit}" "$@"
}

run boot "qemu-exit" 33 \
  "AIOS kernel: booted by Limine" "AIOS kernel: hhdm offset 0x" "AIOS kernel: usable memory" \
  "AIOS kernel: descriptor tables loaded" "AIOS kernel: C++ runtime ok (throw, catch, RTTI)" \
  "AIOS kernel: paging on, kernel page tables at 0x" \
  "AIOS kernel: ACPI S5: PM1a control at port 0x0604, sleep type 0" \
  "AIOS kernel: no NVMe controller" \
  "AIOS kernel: RTC wall clock 20" \
  "AIOS kernel: TSC calibrated at " \
  "AIOS kernel: ISA IRQ 1 routed to I/O APIC 0 pin 1, vector 0x31, masked" \
  "AIOS user: read port 0x64 and wrote port 0x80; the kernel refused the rest" \
  "AIOS kernel: a user domain used its I/O port capabilities and was refused the rest" \
  "AIOS kernel: ACPI MADT: 2 CPUs, 1 I/O APICs, first at 0x00000000fec00000, local APIC at 0x00000000fee00000" \
  "AIOS kernel: PCI 0000:00:00.0 8086:29c0 class 06.00.00" "AIOS kernel: PCI 0000:00:1f.2 8086:2922 class 01.06.01" "AIOS kernel: frame allocator self-check ok" \
  "AIOS kernel: LAPIC timer at 1000 Hz" "AIOS kernel: 10 timer ticks observed" "AIOS kernel: SMP: 2 of 2 CPUs online" \
  "AIOS kernel: SMP: ticket lock exact across 2 CPUs (40000 increments)" \
  "AIOS kernel: SMP: LAPIC timer ticking on 2 CPUs, the clock counts the boot CPU only" \
  "AIOS kernel: capability tables ok (4096 slots, 64 spaces)" \
  "AIOS kernel: domain 1 syscall denied: invalid capability" "AIOS user: hello from domain 1" \
  "AIOS kernel: domain 1 syscall denied: bad user pointer" "AIOS kernel: domain 1 exited with code 0" \
  "AIOS user: client got 40 + 2 = 42 over IPC" "AIOS kernel: domain 3 syscall denied: missing Receive right" \
  "AIOS kernel: domain 2 exited with code 0" "AIOS kernel: domain 3 exited with code 0" \
  "AIOS kernel: finished domains returned every frame and capability" \
  "AIOS user: domain 5 ran while domain 4 was spinning" \
  "AIOS kernel: domain 8 used its DMA page and read the host bridge's vendor id" \
  "AIOS kernel: the deadline stopped a spinning and a blocked domain" \
  "AIOS user: hello from C++ in domain 9" "AIOS kernel: domain 9 exited with code 1777" \
  "AIOS user: 'cancel the running job' is a cancel request" "AIOS kernel: domain 14 exited with code 44" \
  "AIOS user: 'cancel goal 42' is a cancel request for goal 42" "AIOS kernel: a 17-page user image was refused" "AIOS user: 12 KiB of stack used" "AIOS kernel: a user stack holds 12 KiB and its guard page stops an overflow" "AIOS kernel: monotonic clock started for user domains" "AIOS user: the clock moves forward and knows the date" "AIOS kernel: a user domain read a monotonic clock with the wall time" "AIOS user: a timeout woke a wait no earlier than asked, and was replaced and cancelled" "AIOS kernel: a user domain's timeouts woke its waits" "AIOS kernel: 40 domains ran one after another in reused thread slots" "AIOS kernel: 40 SchedContexts were created and dropped in reused slots" "AIOS kernel: domain 16 exited with code 0" "AIOS kernel: domain 21 exited with code 4042" \
  "AIOS user: intent service: move '~/downloads/a.pdf' to '~/docs'" \
  "AIOS user: intent service runs the trained classifier and slot tagger (eval floors 32, 62)" \
  "AIOS user: intent service refused a line with too many words" \
  "AIOS user: intent service refused an unknown tag as malformed" \
  "AIOS user: intent service counted 3 answered, 1 refused, 2 malformed" \
  "AIOS user: completer service runs the trained Q8_0 model (eval floor 20)" \
  "AIOS user: completer over IPC: 'hist' completes to 'history'" \
  "AIOS user: completer answered a 12-character prefix" \
  "AIOS user: completer's top 3 for 'hist': 'history' 'histery' 'histainivt'" \
  "AIOS user: completer's top 3 for 'hist' took fewer model steps than 3 completions" \
  "AIOS user: completer refused 'DO' and rejected a malformed request" \
  "AIOS user: completer gave the top 2 when asked for 2 and rejected k = 0" \
  "AIOS user: completer refused an unknown tag as malformed" \
  "AIOS user: completer service counted 5 answered, 1 refused, 4 malformed" \
  "AIOS user: completer service's step total matches its replies" \
  "AIOS kernel: domain 17 exited with code 0" "AIOS kernel: domain 20 exited with code 1703" \
  "AIOS kernel: domain 19 syscall denied: reserved user stack guard page" \
  "AIOS kernel: virtio-blk MSI-X entry 0 notifies endpoint 3" \
  "AIOS user: virtio-blk request completed by its interrupt" \
  "AIOS user: virtio-blk sector 0: AIOS disk: sector 0 read by an unprivileged driver" \
  "AIOS kernel: domain 10 exited with code 0" \
  "AIOS user: block client got sector 1: AIOS disk: sector 1 served over IPC" \
  "AIOS user: block client checksum: 7fe485168f3879d4" \
  "AIOS user: block client: a sector past the end was refused" \
  "AIOS user: block client wrote sector 2, flushed it and read it back" "AIOS kernel: domain 15 exited with code 0" "AIOS kernel: a SchedContext for an offline CPU was refused" \
  "AIOS kernel: domain 11 ran on CPU 1" "AIOS kernel: domain 11 exited with code 1777" \
  "AIOS kernel: domain 12 exited with code 0" "AIOS kernel: domain 13 exited with code 0" \
  "AIOS kernel: IPC across CPUs wakes the other CPU at once" "AIOS kernel: IPC system calls run without the big kernel lock" "AIOS kernel: IPC system calls check and copy without the big kernel lock" "AIOS kernel: unlocked IPC wake-ups never look idle to the boot CPU" "AIOS kernel: blocking IPC hands the CPU over without the big kernel lock" "AIOS kernel: SchedContext slots survive failed creations" "AIOS kernel: domain 5 exited with code 0" \
  "AIOS kernel: domain 4 stopped at its deadline" "AIOS kernel: ready"

if ! dd if="${AIOS_DISK}" bs=512 skip=2 count=1 status=none | grep -qF "AIOS disk: sector 2 written over IPC"; then
  echo "kernel-tests: sector 2 of ${AIOS_DISK} does not hold the block client's write" >&2
  exit 1
fi
echo "kernel-tests: the block client's write reached the disk image"

# Without AIOS_DISK_WRITABLE the disk is read-only: the driver refuses the write and the image
# stays byte-identical.
before="$(sha256sum "${AIOS_DISK}")"
AIOS_DISK_WRITABLE=0 run read-only-disk "qemu-exit" 33 \
  "AIOS user: block client: the disk is read-only, so its write was refused" \
  "AIOS kernel: domain 15 exited with code 0" "AIOS kernel: ready"
if [ "$(sha256sum "${AIOS_DISK}")" != "${before}" ]; then
  echo "kernel-tests: the read-only disk image changed" >&2
  exit 1
fi

# ACPI soft power-off: the kernel writes the DSDT's \_S5 sleep type to PM1a control and QEMU
# powers off (status 0) instead of leaving through isa-debug-exit.
run acpi-poweroff "qemu-exit acpi-poweroff" 0 \
  "AIOS kernel: ACPI S5: PM1a control at port 0x0604" "AIOS kernel: powering off through ACPI S5"

# Reboot through the FADT reset register; QEMU runs with -no-reboot, so a reset ends it (status 0).
# The kernel announces the keyboard-controller fallback before trying it, so its absence shows the
# FADT write itself reset the machine.
run reboot "qemu-exit reboot" 0 \
  "AIOS kernel: ACPI reset register: I/O port 0x0cf9, value 0x0f" \
  "AIOS kernel: rebooting through the ACPI reset register" \
  "!AIOS kernel: the ACPI reset register did not reset the machine" \
  "!AIOS kernel: the machine is still running after the reset"

# The fallback on its own: the keyboard controller's reset line, without the reset register.
run reboot-kbc "qemu-exit reboot-kbc" 0 \
  "AIOS kernel: rebooting through the keyboard controller" \
  "!AIOS kernel: the machine is still running after the reset"

# The clock domain checks the degraded clocks the kernel can offer: none at all, or one without
# the RTC's wall time (roadmap M14.2c).
run clock-no-tsc "qemu-exit clock-no-tsc" 33 \
  "AIOS kernel: no monotonic clock for user domains" "AIOS user: the kernel has no clock and says so" \
  "AIOS kernel: a user domain was told there is no clock" \
  "AIOS kernel: no clock, so the timeout domain does not run" "AIOS kernel: ready"
run clock-no-rtc "qemu-exit clock-no-rtc" 33 \
  "AIOS kernel: monotonic clock started for user domains" "AIOS user: the clock moves forward and has no wall time" \
  "AIOS kernel: a user domain read a monotonic clock without a wall time" "AIOS kernel: ready"

# The keyboard driver domain sets up the i8042 and decodes what QEMU types once it is ready
# (roadmap M14.1b2b): IRQ 1 through the I/O APIC to its endpoint, scan codes through its port caps.
# It edits the line as it goes (M14.1c1): the x is erased with Backspace, a Ctrl+U line is dropped.
AIOS_SENDKEYS="AIOS user: keyboard ready|q q ctrl-u h x backspace i shift-1 ret" run keyboard "qemu-exit keyboard" 33 \
  "AIOS user: keyboard ready" "hx"$'\b'" "$'\b'"i!" "AIOS user: keyboard typed 'hi!'" \
  "AIOS kernel: the keyboard domain read a line typed on IRQ 1" "AIOS kernel: ready"

run breakpoint "qemu-exit selftest-int3" 33 \
  "AIOS kernel: trap #BP (vector 3)" "AIOS kernel: selftest resumed after #BP" "AIOS kernel: ready"

run invalid-opcode "qemu-exit selftest-ud2" 35 \
  "AIOS kernel: fatal #UD (vector 6)" "rip 0xffffffff8" "AIOS kernel: halted"

run page-fault "qemu-exit selftest-pf" 35 \
  "AIOS kernel: fatal #PF (vector 14)" "cr2 0x0000000000000010" "error 0x0000000000000002"

run uncaught-exception "qemu-exit selftest-uncaught" 35 \
  "AIOS kernel: terminate called" "AIOS kernel: halted"

# Kernel page tables enforce W^X: rodata is read-only and data is not executable.
run write-rodata "qemu-exit selftest-write-rodata" 35 \
  "AIOS kernel: fatal #PF (vector 14)" "error 0x0000000000000003"

run write-hhdm-rodata "qemu-exit selftest-write-hhdm-rodata" 35 \
  "AIOS kernel: fatal #PF (vector 14)" "error 0x0000000000000003"

run double-fault "qemu-exit selftest-double-fault" 35 \
  "AIOS kernel: fatal #DF (vector 8)"

run exec-data "qemu-exit selftest-exec-data" 35 \
  "AIOS kernel: fatal #PF (vector 14)" "error 0x0000000000000011"

# A user-mode fault kills only the domain; the kernel carries on.
run user-fault "qemu-exit selftest-user-fault" 33 \
  "AIOS kernel: domain 1 killed by #PF" "AIOS kernel: ready"

# An NVMe controller next to the virtio disk (roadmap M14.4b): the kernel resets it, enables it
# with an admin queue, identifies it and stops it again. Then the polled driver domain (M14.4c2)
# brings it up itself, reads LBA 0 through I/O queue 1 and serves the block protocol to domain 55
# (M14.4c3a), whose client checks this image (so only with `nvme-test`). Without a controller the
# boot only says so.
printf 'AIOS nvme: namespace 1\n' >"${out}/nvme.img"
truncate -s 1M "${out}/nvme.img"
printf 'AIOS nvme: sector 1 served over IPC\n' | dd of="${out}/nvme.img" bs=512 seek=1 conv=notrunc status=none
AIOS_NVME="${out}/nvme.img" run nvme "qemu-exit nvme-test" 33 \
  "AIOS kernel: NVMe controller \"QEMU NVMe Ctrl\"" "AIOS user: NVMe driver domain enabled \"QEMU NVMe Ctrl\"" \
  "AIOS user: NVMe LBA 0: AIOS nvme: namespace 1" "AIOS kernel: domain 54 exited with code 0" \
  "AIOS user: NVMe client got sector 1: AIOS nvme: sector 1 served over IPC" \
  "AIOS user: NVMe client: a sector past the end and a write were refused" \
  "AIOS kernel: NVMe MSI-X interrupts delivered to endpoint 17: " \
  "AIOS user: NVMe driver woke on an MSI-X notification" \
  "AIOS kernel: the NVMe driver domain served a client, woken by MSI-X" "AIOS kernel: ready"
# With MSI-X entry 0 masked no completion interrupt arrives: the driver's timeout (roadmap M14.9b)
# ends its first read with CommandTimeout, so it stops the controller and exits with 50 (a failed
# read) well before the domain deadline; its client, left without a driver, is stopped there and
# the boot fails. QEMU posts the completion after the doorbell write returns, so the driver's first
# look finds the ring empty and it does wait.
AIOS_NVME="${out}/nvme.img" run nvme-msix-masked "qemu-exit nvme-test nvme-msix-masked" 35 \
  "AIOS user: NVMe driver domain enabled \"QEMU NVMe Ctrl\"" \
  "AIOS kernel: domain 54 exited with code 50" '!AIOS kernel: domain 54 stopped at its deadline' \
  "AIOS kernel: the NVMe driver domain did not finish serving its client" \
  '!AIOS user: NVMe LBA 0' '!AIOS kernel: the NVMe driver domain served a client'

# The core Governor suite (tests/unit/governor_test.cpp) compiled into a kernel image and run at boot.
run_image "${kernel%.elf}-governor-tests.elf" governor-suite "qemu-exit" 33 \
  "AIOS kernel: governor tests: " "AIOS kernel: ready"

echo "kernel-tests: all scenarios passed"

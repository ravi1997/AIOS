#pragma once

// Local APIC timer: the kernel's only clock. Time inside the kernel is a count of ticks, never wall
// time, so a recorded run can be replayed tick for tick. The tick period is calibrated once at boot
// against the legacy PIT; everything after calibration counts ticks.

#include <cstdint>
#include <expected>

#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/mm/frame_allocator.hpp"

namespace aios::kernel::arch::lapic {

inline constexpr std::uint8_t kTimerVector = 0x20;
inline constexpr std::uint8_t kSpuriousVector = 0xFF;
/// Inter-processor interrupt that only wakes its target from an idle wait (see send_wake).
inline constexpr std::uint8_t kWakeVector = 0xF0;

/// Maps and enables the boot CPU's local APIC, calibrates its timer and starts it at `hz`
/// periodic interrupts on kTimerVector. Interrupts stay disabled; the caller enables them.
std::expected<void, mm::MmError> start_timer(std::uint32_t hz) noexcept;

/// Starts the calling application processor's timer at the boot CPU's calibrated rate (every local
/// APIC sits at the same address, so the boot CPU's mapping serves all). False before start_timer.
bool start_timer_on_this_cpu() noexcept;

/// Sends kWakeVector to the processor whose local APIC id is `apic_id`, and waits until the local
/// APIC has delivered it. Call with interrupts off. A target waiting in `sti; hlt` wakes up; one in
/// the kernel takes it at its next `sti`, so no wake-up is lost.
void send_wake(std::uint32_t apic_id) noexcept;

/// The rate the kernel runs the timer at: one tick per millisecond.
inline constexpr std::uint32_t kTickHz = 1000;

/// Ticks since start_timer, counted by the boot CPU's timer interrupt only: the kernel's clock.
std::uint64_t ticks() noexcept;

/// Timer interrupts taken by processor `cpu` (0 is the boot CPU); 0 for an unknown index.
std::uint64_t cpu_ticks(std::uint32_t cpu) noexcept;

/// Called on every tick of every processor, after the count is updated and the interrupt acknowledged.
void set_tick_hook(void (*hook)(InterruptFrame& frame) noexcept) noexcept;

/// Signals end of interrupt to the local APIC.
void eoi() noexcept;

/// The calling processor's local APIC id (xAPIC ID register, bits 24-31).
std::uint32_t local_apic_id() noexcept;

}  // namespace aios::kernel::arch::lapic

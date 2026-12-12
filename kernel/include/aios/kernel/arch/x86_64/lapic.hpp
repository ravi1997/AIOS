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

/// Maps and enables the boot CPU's local APIC, calibrates its timer and starts it at `hz`
/// periodic interrupts on kTimerVector. Interrupts stay disabled; the caller enables them.
std::expected<void, mm::MmError> start_timer(std::uint32_t hz) noexcept;

/// Ticks since start_timer, counted by the timer interrupt.
std::uint64_t ticks() noexcept;

/// Called on every tick, after the count is updated and the interrupt acknowledged.
void set_tick_hook(void (*hook)(InterruptFrame& frame) noexcept) noexcept;

/// Signals end of interrupt to the local APIC.
void eoi() noexcept;

}  // namespace aios::kernel::arch::lapic

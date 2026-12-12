#pragma once

// Application processor bring-up through Limine's MP feature. Each started processor loads the
// kernel's page tables, its own GDT and TSS, the shared IDT and the boot CPU's control registers,
// reports itself online, joins the lock check, then starts its local APIC timer and sleeps between
// ticks. Scheduling on them is later work (M6.16d).

#include <cstdint>

#include "aios/kernel/boot/limine.hpp"

namespace aios::kernel::arch::smp {

struct StartReport {
    std::uint64_t listed = 0;   // processors the bootloader reported, boot CPU included
    std::uint32_t started = 0;  // application processors released
    bool refused = false;       // the response was inconsistent, so none were released
};

/// Releases the application processors listed in `boot.mp`. Call once, after paging and the IDT are
/// set up on the boot CPU. Returns at once; use cpus_online() to wait for them.
StartReport start_application_processors(const limine::BootInfo& boot) noexcept;

/// Processors that finished their setup, boot CPU included.
std::uint32_t cpus_online() noexcept;

/// Index of the calling processor (0 is the boot CPU), from its initial local APIC id (CPUID leaf 1).
/// Before start_application_processors, or on a processor the kernel did not start, returns 0xFFFFFFFF.
std::uint32_t current_cpu() noexcept;

/// True on the boot CPU, and on every path before application processors start. Interrupt paths use
/// it to keep scheduler state (preemption, the current thread) to the boot CPU until M6.16d.
bool on_boot_cpu() noexcept;

/// Increments each processor adds to the shared counter in the lock check.
inline constexpr std::uint32_t kLockRounds = 20000;

/// Starts the lock check: every online application processor, and then the calling boot CPU, adds
/// kLockRounds to one plain counter while holding a shared TicketLock.
void start_lock_check() noexcept;

/// Application processors that finished their part of the lock check.
std::uint32_t lock_check_finished() noexcept;

/// The shared counter, and whether every processor found its own index through current_cpu().
std::uint64_t lock_check_total() noexcept;
bool every_cpu_knew_its_index() noexcept;

}  // namespace aios::kernel::arch::smp

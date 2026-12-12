#pragma once

// Application processor bring-up through Limine's MP feature. Each started processor loads the
// kernel's page tables, its own GDT and TSS, the shared IDT and the boot CPU's control registers,
// reports itself online and parks with interrupts off. Scheduling on them is later work.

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

}  // namespace aios::kernel::arch::smp

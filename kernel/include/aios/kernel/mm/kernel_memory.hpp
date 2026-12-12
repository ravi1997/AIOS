#pragma once

#include <cstdint>
#include <expected>

#include "aios/kernel/boot/limine.hpp"
#include "aios/kernel/mm/frame_allocator.hpp"

namespace aios::kernel::mm {

struct MemoryReport {
    PhysAddr page_tables;
    std::uint64_t free_frames;
};

/// Builds the frame allocator from the boot memory map, then the kernel's own page tables:
/// text read-execute, rodata read-only, data read-write no-execute, and the HHDM read-write
/// no-execute over every RAM region the bootloader reported. Switches CR3 to them.
std::expected<MemoryReport, MmError> init(const limine::BootInfo& boot) noexcept;

/// The kernel's frame allocator. Valid after init().
FrameAllocator& frames() noexcept;

/// Turns a physical address into a pointer through the HHDM. Valid after init().
void* phys_to_virt(PhysAddr p) noexcept;

}  // namespace aios::kernel::mm

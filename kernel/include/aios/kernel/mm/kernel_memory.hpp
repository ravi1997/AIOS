#pragma once

#include <cstdint>
#include <expected>

#include "aios/kernel/boot/limine.hpp"
#include "aios/kernel/mm/frame_allocator.hpp"
#include "aios/kernel/mm/page_mapper.hpp"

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

/// Maps one 4 KiB page of device registers at HHDM + `phys`, uncached, and returns its address.
/// Mapping the same page again returns the existing mapping. Valid after init().
std::expected<void*, MmError> map_mmio(PhysAddr phys) noexcept;

/// A user address space: private lower half, kernel upper half shared with every other space.
struct AddressSpace {
    PhysAddr root;
};

/// The highest user address plus one (the lower canonical half).
inline constexpr std::uint64_t kUserTop = 0x0000800000000000;

std::expected<AddressSpace, MmError> new_user_space() noexcept;

/// Allocates a zeroed frame, copies `contents` (at most one page) into it and maps it at the
/// page-aligned user address `virt` with `flags` plus User.
std::expected<void, MmError> map_user_page(AddressSpace space, std::uint64_t virt, PageFlags flags,
                                           const void* contents, std::uint64_t size) noexcept;

/// Copies `size` bytes from user address `virt` into `out` after checking that every byte is
/// mapped user-readable. Reads through the HHDM, so it works with SMAP on.
std::expected<void, MmError> copy_from_user(AddressSpace space, std::uint64_t virt, void* out,
                                            std::uint64_t size) noexcept;

/// Checks that every byte of [virt, virt + size) is mapped user-accessible (and user-writable when
/// `write`), without touching it.
std::expected<void, MmError> check_user_range(AddressSpace space, std::uint64_t virt, std::uint64_t size,
                                              bool write) noexcept;

/// Copies `size` bytes from `in` to user address `virt` after checking that every byte is mapped
/// user-writable. Writes through the HHDM, so it works with SMAP on.
std::expected<void, MmError> copy_to_user(AddressSpace space, std::uint64_t virt, const void* in,
                                          std::uint64_t size) noexcept;

/// Frees every frame of `space`: its user pages, its page tables and its root. The kernel half
/// is shared and stays. `space` must not be loaded in CR3.
void destroy_user_space(AddressSpace space) noexcept;

/// The HHDM bytes of firmware memory [phys, phys + size), or null unless the whole range lies in one
/// memory map entry that the HHDM covers. For reading ACPI tables, which Limine keeps there.
const std::byte* firmware_bytes(std::uint64_t phys, std::uint64_t size) noexcept;

/// Maps the existing frame `phys` at user address `virt` with `flags` (plus User and Borrowed: the
/// space does not own it, so tearing the space down leaves it alone).
std::expected<void, MmError> map_user_frame(AddressSpace space, std::uint64_t virt, PhysAddr phys,
                                            PageFlags flags) noexcept;

/// Loads `space`'s tables into CR3.
void activate(AddressSpace space) noexcept;

/// Loads the kernel's own tables into CR3.
void activate_kernel() noexcept;

/// Turns a physical address into a pointer through the HHDM. Valid after init().
void* phys_to_virt(PhysAddr p) noexcept;

}  // namespace aios::kernel::mm

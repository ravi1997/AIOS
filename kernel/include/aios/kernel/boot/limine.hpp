#pragma once

// The subset of the Limine boot protocol (base revision 6) that AIOS uses, as typed C++.
// Layouts and magic numbers follow limine-protocol's PROTOCOL.md and limine.h (0BSD).
// Requests live in the .limine_requests section, between the start and end markers.

#include <cstdint>

namespace aios::kernel::limine {

inline constexpr std::uint64_t kCommonMagic0 = 0xc7b1dd30df4c8b88;
inline constexpr std::uint64_t kCommonMagic1 = 0x0a82e883a194f07b;
inline constexpr std::uint64_t kBaseRevision = 6;

struct HhdmResponse {
    std::uint64_t revision;
    std::uint64_t offset;
};

struct HhdmRequest {
    std::uint64_t id[4];
    std::uint64_t revision;
    HhdmResponse* response;
};

enum class MemmapType : std::uint64_t {
    Usable = 0,
    Reserved = 1,
    AcpiReclaimable = 2,
    AcpiNvs = 3,
    BadMemory = 4,
    BootloaderReclaimable = 5,
    ExecutableAndModules = 6,
    Framebuffer = 7,
    ReservedMapped = 8,
};

struct MemmapEntry {
    std::uint64_t base;
    std::uint64_t length;
    MemmapType type;
};

struct MemmapResponse {
    std::uint64_t revision;
    std::uint64_t entry_count;
    MemmapEntry** entries;
};

struct MemmapRequest {
    std::uint64_t id[4];
    std::uint64_t revision;
    MemmapResponse* response;
};

struct ExecutableCmdlineResponse {
    std::uint64_t revision;
    const char* cmdline;
};

struct ExecutableCmdlineRequest {
    std::uint64_t id[4];
    std::uint64_t revision;
    ExecutableCmdlineResponse* response;
};

struct ExecutableAddressResponse {
    std::uint64_t revision;
    std::uint64_t physical_base;
    std::uint64_t virtual_base;
};

struct ExecutableAddressRequest {
    std::uint64_t id[4];
    std::uint64_t revision;
    ExecutableAddressResponse* response;
};

struct RsdpResponse {
    std::uint64_t revision;
    std::uint64_t address;  // HHDM virtual address in base revision 6
};

struct RsdpRequest {
    std::uint64_t id[4];
    std::uint64_t revision;
    RsdpResponse* response;
};

struct MpInfo;
using GotoAddress = void (*)(MpInfo* info);

/// One processor in the MP response. The bootloader parks each application processor until
/// `goto_address` is written, then jumps there in long mode with `info` in RDI.
struct MpInfo {
    std::uint32_t processor_id;
    std::uint32_t lapic_id;
    std::uint64_t reserved;
    GotoAddress goto_address;
    std::uint64_t extra_argument;
};

struct MpResponse {
    std::uint64_t revision;
    std::uint32_t flags;
    std::uint32_t bsp_lapic_id;
    std::uint64_t cpu_count;
    MpInfo** cpus;
};

struct MpRequest {
    std::uint64_t id[4];
    std::uint64_t revision;
    MpResponse* response;
    std::uint64_t flags;  // bit 0 asks for x2APIC; AIOS uses xAPIC
};

/// What the kernel learned from the bootloader. Filled by `boot::collect()` before anything else runs.
struct BootInfo {
    std::uint64_t hhdm_offset = 0;
    MemmapEntry** memmap = nullptr;
    std::uint64_t memmap_count = 0;
    const char* cmdline = nullptr;  // null when the bootloader passed none
    std::uint64_t kernel_phys_base = 0;
    std::uint64_t kernel_virt_base = 0;
    std::uint64_t rsdp_phys = 0;  // 0 when the machine has no ACPI
    MpResponse* mp = nullptr;     // null when the bootloader did not start the MP feature
};

}  // namespace aios::kernel::limine

namespace aios::kernel::limine {

/// True when the loaded bootloader speaks base revision `kBaseRevision`.
bool base_revision_supported() noexcept;

/// Read the bootloader's responses. Call once, first thing in kmain.
BootInfo collect() noexcept;

}  // namespace aios::kernel::limine

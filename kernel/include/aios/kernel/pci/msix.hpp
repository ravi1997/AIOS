#pragma once

// MSI-X: a PCI function signals an interrupt by writing a message to the address in one of its
// MSI-X table entries. Only the kernel programs the table (drivers never get its BAR page), so a
// driver cannot aim its device's interrupts anywhere else. This header finds the MSI-X capability
// and encodes table entries for x86 local APICs. Header-only and hosted-tested: `read_byte(offset)`
// reads configuration space.

#include <cstddef>
#include <cstdint>
#include <expected>

namespace aios::kernel::pci {

struct MsixInfo {
    std::uint8_t cap_offset = 0;  ///< where the capability is in configuration space
    std::uint8_t table_bar = 0;
    std::uint32_t table_offset = 0;
    std::uint16_t table_size = 0;  ///< entries
};

enum class MsixError : std::uint8_t {
    NotFound,   ///< no capability list, or no MSI-X capability in it
    Malformed,  ///< the list loops or points outside configuration space
};

/// One 16-byte MSI-X table entry.
struct MsixEntry {
    std::uint32_t address_low = 0;
    std::uint32_t address_high = 0;
    std::uint32_t data = 0;
    std::uint32_t control = 0;  ///< bit 0 masks the entry
};
static_assert(sizeof(MsixEntry) == 16);

template <class ReadByte>
std::expected<MsixInfo, MsixError> find_msix(ReadByte read_byte) {
    constexpr std::uint8_t kStatusHasCaps = 0x10;
    constexpr std::uint8_t kMsixId = 0x11;
    constexpr int kMaxCaps = 48;
    if ((read_byte(0x06) & kStatusHasCaps) == 0) {
        return std::unexpected(MsixError::NotFound);
    }
    std::size_t at = read_byte(0x34) & 0xFCU;
    for (int seen = 0; at != 0; ++seen) {
        if (seen == kMaxCaps || at < 0x40 || at > 0xF4) {
            return std::unexpected(MsixError::Malformed);
        }
        if (read_byte(at) == kMsixId) {
            auto read32 = [&](std::size_t p) {
                return static_cast<std::uint32_t>(read_byte(p)) | (static_cast<std::uint32_t>(read_byte(p + 1)) << 8) |
                       (static_cast<std::uint32_t>(read_byte(p + 2)) << 16) |
                       (static_cast<std::uint32_t>(read_byte(p + 3)) << 24);
            };
            const auto control = static_cast<std::uint16_t>(read_byte(at + 2) | (read_byte(at + 3) << 8));
            const std::uint32_t table = read32(at + 4);
            return MsixInfo{.cap_offset = static_cast<std::uint8_t>(at),
                            .table_bar = static_cast<std::uint8_t>(table & 0x7U),
                            .table_offset = table & ~0x7U,
                            .table_size = static_cast<std::uint16_t>((control & 0x7FFU) + 1)};
        }
        at = read_byte(at + 1) & 0xFCU;
    }
    return std::unexpected(MsixError::NotFound);
}

/// An entry that delivers `vector` to the local APIC `apic_id` (physical destination, fixed
/// delivery, edge triggered), unmasked.
constexpr MsixEntry msix_entry(std::uint8_t apic_id, std::uint8_t vector) noexcept {
    return MsixEntry{.address_low = 0xFEE00000U | (static_cast<std::uint32_t>(apic_id) << 12),
                     .address_high = 0,
                     .data = vector,
                     .control = 0};
}

/// Whether MSI-X table entry 0 at physical `table_phys` lies in one 4 KiB page that is none of the
/// `driver_pages` pages handed to a driver starting at the page of `driver_base`. Compares physical
/// pages, not BAR indexes: two small BARs can share a page.
constexpr bool msix_entry0_placement_ok(std::uint64_t table_phys, std::uint64_t driver_base,
                                        std::uint64_t driver_pages) noexcept {
    constexpr std::uint64_t kPage = 4096;
    if ((table_phys % kPage) + sizeof(MsixEntry) > kPage) {
        return false;  // entry 0 would cross into the next page
    }
    const std::uint64_t page = table_phys / kPage;
    const std::uint64_t first = driver_base / kPage;
    return page < first || page - first >= driver_pages;
}

/// The message control word with MSI-X enabled (bit 15) and the function mask (bit 14) cleared.
constexpr std::uint16_t msix_control_enabled(std::uint16_t control) noexcept {
    return static_cast<std::uint16_t>((control | 0x8000U) & ~0x4000U);
}

}  // namespace aios::kernel::pci

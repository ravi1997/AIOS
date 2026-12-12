#pragma once

// Locating a virtio 1.x PCI device's structures: the vendor-specific capabilities in its PCI
// capability list say which BAR, and where in it, the common configuration, notification area,
// ISR status and device-specific configuration live. The list comes from the device, so a loop
// or an out-of-range pointer is refused. Header-only and hosted-tested: `read_byte(offset)` reads
// configuration space.

#include <cstdint>
#include <expected>

namespace aios::kernel::virtio {

struct Region {
    std::uint8_t bar = 0;
    std::uint32_t offset = 0;
    std::uint32_t length = 0;
    bool found = false;
};

struct PciCaps {
    Region common;
    Region notify;
    Region isr;
    Region device;
    std::uint32_t notify_multiplier = 0;
};

enum class CapsError : std::uint8_t {
    Missing,    ///< no capability list, or a required structure is absent
    Malformed,  ///< the list loops or points outside configuration space
};

template <class ReadByte>
std::expected<PciCaps, CapsError> read_caps(ReadByte read_byte) {
    constexpr std::uint8_t kStatusHasCaps = 0x10;
    constexpr std::uint8_t kVendorCap = 0x09;
    constexpr int kMaxCaps = 48;  // (256 - 64) / 4: more than that means a loop
    auto read32 = [&](std::size_t at) {
        return static_cast<std::uint32_t>(read_byte(at)) | (static_cast<std::uint32_t>(read_byte(at + 1)) << 8) |
               (static_cast<std::uint32_t>(read_byte(at + 2)) << 16) |
               (static_cast<std::uint32_t>(read_byte(at + 3)) << 24);
    };
    if ((read_byte(0x06) & kStatusHasCaps) == 0) {
        return std::unexpected(CapsError::Missing);
    }
    PciCaps caps;
    std::size_t at = read_byte(0x34) & 0xFCU;
    for (int seen = 0; at != 0; ++seen) {
        if (seen == kMaxCaps || at < 0x40 || at > 0xFC) {
            return std::unexpected(CapsError::Malformed);
        }
        if (read_byte(at) == kVendorCap && read_byte(at + 2) >= 16) {
            Region r{.bar = read_byte(at + 4), .offset = read32(at + 8), .length = read32(at + 12), .found = true};
            Region* slot = nullptr;
            switch (read_byte(at + 3)) {
                case 1: slot = &caps.common; break;
                case 2: slot = &caps.notify; break;
                case 3: slot = &caps.isr; break;
                case 4: slot = &caps.device; break;
                default: break;
            }
            if (slot != nullptr && !slot->found) {
                *slot = r;
                if (slot == &caps.notify) {
                    if (read_byte(at + 2) < 20 || at + 20 > 0x100) {
                        return std::unexpected(CapsError::Malformed);
                    }
                    caps.notify_multiplier = read32(at + 16);
                }
            }
        }
        at = read_byte(at + 1) & 0xFCU;
    }
    if (!caps.common.found || !caps.notify.found || !caps.isr.found || !caps.device.found) {
        return std::unexpected(CapsError::Missing);
    }
    return caps;
}

}  // namespace aios::kernel::virtio

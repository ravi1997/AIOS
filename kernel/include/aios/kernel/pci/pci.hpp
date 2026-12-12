#pragma once

// PCI Express device discovery through ECAM (the memory-mapped configuration space that the ACPI
// MCFG table describes). Enumeration is a deterministic brute-force scan in bus, device, function
// order, so the same machine always yields the same device list.
// Header-only and hardware-free: `Env::config(phys)` returns the 4 KiB configuration space at
// physical address `phys` (MMIO in the kernel, a buffer in tests), or null if it cannot be mapped.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>

#include "aios/kernel/acpi/acpi.hpp"

namespace aios::kernel::pci {

struct EcamRegion {
    std::uint64_t base = 0;  ///< physical address of bus 0's configuration space in this segment
    std::uint16_t segment = 0;
    std::uint8_t start_bus = 0;
    std::uint8_t end_bus = 0;
};

inline constexpr std::size_t kMaxRegions = 4;
inline constexpr std::size_t kMaxDevices = 64;

struct Mcfg {
    std::array<EcamRegion, kMaxRegions> regions{};
    std::size_t count = 0;
};

/// The ECAM regions listed by the MCFG table.
template <class Env>
std::expected<Mcfg, acpi::AcpiError> read_mcfg(acpi::Tables<Env>& tables) {
    auto t = tables.find("MCFG");
    if (!t) {
        return std::unexpected(t.error());
    }
    constexpr std::size_t kFirst = 44;  // header, then 8 reserved bytes
    constexpr std::size_t kEntry = 16;
    const std::byte* p = tables.bytes(*t);
    if (p == nullptr || t->length < kFirst || (t->length - kFirst) % kEntry != 0) {
        return std::unexpected(acpi::AcpiError::BadTable);
    }
    Mcfg m;
    for (std::size_t at = kFirst; at < t->length && m.count < kMaxRegions; at += kEntry) {
        EcamRegion r;
        std::memcpy(&r.base, p + at, 8);
        std::memcpy(&r.segment, p + at + 8, 2);
        r.start_bus = std::to_integer<std::uint8_t>(p[at + 10]);
        r.end_bus = std::to_integer<std::uint8_t>(p[at + 11]);
        if (r.end_bus < r.start_bus) {
            return std::unexpected(acpi::AcpiError::BadTable);
        }
        m.regions[m.count++] = r;
    }
    return m;
}

/// Physical address of a function's configuration space inside `r`.
constexpr std::uint64_t config_address(const EcamRegion& r, std::uint8_t bus, std::uint8_t device,
                                       std::uint8_t function) noexcept {
    return r.base + ((static_cast<std::uint64_t>(bus) << 20) | (static_cast<std::uint64_t>(device) << 15) |
                     (static_cast<std::uint64_t>(function) << 12));
}

struct Device {
    std::uint16_t segment = 0;
    std::uint8_t bus = 0;
    std::uint8_t device = 0;
    std::uint8_t function = 0;
    std::uint16_t vendor = 0;
    std::uint16_t device_id = 0;
    std::uint8_t class_code = 0;
    std::uint8_t subclass = 0;
    std::uint8_t prog_if = 0;
    std::uint8_t header_type = 0;  ///< without the multi-function bit

    friend constexpr bool operator==(const Device&, const Device&) = default;
};

struct DeviceList {
    std::array<Device, kMaxDevices> devices{};
    std::size_t count = 0;
    std::size_t dropped = 0;  ///< found but beyond kMaxDevices
};

namespace detail {

inline std::uint32_t read32(const volatile std::uint32_t* config, std::size_t offset) noexcept {
    return config[offset / 4];
}

}  // namespace detail

/// Every present function in every region, in bus, device, function order. Functions 1-7 are only
/// probed when function 0 says the device is multi-function.
template <class Env>
DeviceList enumerate(Env& env, const Mcfg& mcfg) {
    DeviceList out;
    auto probe = [&](const EcamRegion& r, std::uint8_t bus, std::uint8_t dev, std::uint8_t fn) -> std::uint8_t {
        const volatile std::uint32_t* config = env.config(config_address(r, bus, dev, fn));
        if (config == nullptr) {
            return 0;
        }
        const std::uint32_t id = detail::read32(config, 0x00);
        if ((id & 0xFFFFU) == 0xFFFFU) {
            return 0;  // no function here
        }
        const std::uint32_t class_reg = detail::read32(config, 0x08);
        const auto header = static_cast<std::uint8_t>(detail::read32(config, 0x0C) >> 16);
        if (out.count == kMaxDevices) {
            ++out.dropped;
            return static_cast<std::uint8_t>(header | 0x01U);
        }
        out.devices[out.count++] = Device{.segment = r.segment,
                                          .bus = bus,
                                          .device = dev,
                                          .function = fn,
                                          .vendor = static_cast<std::uint16_t>(id & 0xFFFFU),
                                          .device_id = static_cast<std::uint16_t>(id >> 16),
                                          .class_code = static_cast<std::uint8_t>(class_reg >> 24),
                                          .subclass = static_cast<std::uint8_t>(class_reg >> 16),
                                          .prog_if = static_cast<std::uint8_t>(class_reg >> 8),
                                          .header_type = static_cast<std::uint8_t>(header & 0x7FU)};
        return static_cast<std::uint8_t>(header | 0x01U);  // nonzero: present
    };
    for (std::size_t i = 0; i < mcfg.count; ++i) {
        const EcamRegion& r = mcfg.regions[i];
        for (unsigned bus = r.start_bus; bus <= r.end_bus; ++bus) {
            for (std::uint8_t dev = 0; dev < 32; ++dev) {
                const std::uint8_t header = probe(r, static_cast<std::uint8_t>(bus), dev, 0);
                if (header == 0 || (header & 0x80U) == 0) {
                    continue;
                }
                for (std::uint8_t fn = 1; fn < 8; ++fn) {
                    (void)probe(r, static_cast<std::uint8_t>(bus), dev, fn);
                }
            }
        }
    }
    return out;
}

}  // namespace aios::kernel::pci

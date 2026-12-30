#pragma once

// The I/O APIC (roadmap M14.1b1): where an ISA IRQ arrives (the MADT's interrupt source overrides),
// which I/O APIC serves a global system interrupt, and the redirection entry that sends it to a
// vector on one CPU. Register access goes through a Regs type (select, read, write over IOREGSEL
// and IOWIN), so this is tested hosted.

#include <cstddef>
#include <cstdint>
#include <optional>

#include "aios/kernel/acpi/acpi.hpp"

namespace aios::kernel::arch::ioapic {

/// Where an interrupt arrives: its global system interrupt and its signalling.
struct Route {
    std::uint32_t gsi = 0;
    bool active_low = false;
    bool level = false;
};

/// The route of ISA IRQ `irq`. Without an override it is GSI `irq`, edge-triggered, active high
/// (the ISA bus default); an override can move it and set polarity (flags bits 0-1: 01 high,
/// 11 low) and trigger mode (bits 2-3: 01 edge, 11 level), where 00 keeps the bus default.
inline Route isa_route(const acpi::Madt& madt, std::uint8_t irq) noexcept {
    Route r{.gsi = irq};
    for (std::size_t i = 0; i < madt.override_count && i < madt.overrides.size(); ++i) {
        const auto& o = madt.overrides[i];
        if (o.source == irq) {
            r.gsi = o.gsi;
            r.active_low = (o.flags & 0x3U) == 0x3U;
            r.level = ((o.flags >> 2U) & 0x3U) == 0x3U;
        }
    }
    return r;
}

struct Pin {
    std::size_t index = 0;  ///< into madt.io_apics
    std::uint32_t pin = 0;  ///< redirection entry on that I/O APIC
};

/// The I/O APIC whose GSI range holds `gsi` (the one with the highest base not above it), or
/// nullopt when the MADT lists none. Whether the pin exists is for program() to check.
inline std::optional<Pin> io_apic_for(const acpi::Madt& madt, std::uint32_t gsi) noexcept {
    std::optional<Pin> best;
    for (std::size_t i = 0; i < madt.io_apic_count && i < madt.io_apics.size(); ++i) {
        const auto base = madt.io_apics[i].gsi_base;
        if (base <= gsi && (!best || base > madt.io_apics[best->index].gsi_base)) {
            best = Pin{.index = i, .pin = gsi - base};
        }
    }
    return best;
}

/// A redirection entry: fixed delivery of `vector` to the CPU with local APIC id `apic_id`
/// (physical destination mode), with the route's polarity and trigger, masked or not.
constexpr std::uint64_t redirection_entry(std::uint8_t vector, std::uint8_t apic_id, Route route,
                                          bool masked) noexcept {
    std::uint64_t e = vector;
    if (route.active_low) {
        e |= std::uint64_t{1} << 13U;
    }
    if (route.level) {
        e |= std::uint64_t{1} << 15U;
    }
    if (masked) {
        e |= std::uint64_t{1} << 16U;
    }
    return e | (std::uint64_t{apic_id} << 56U);
}

/// The last redirection entry the I/O APIC has (version register bits 16-23).
template <class Regs>
std::uint32_t max_pin(Regs& regs) {
    regs.select(0x01);
    return (regs.read() >> 16U) & 0xFFU;
}

/// Writes `entry` to redirection entry `pin`: the high word (destination) first, so the low word,
/// which holds the mask, takes effect last. False, writing nothing, when the pin does not exist
/// or its registers cannot be indexed.
template <class Regs>
bool program(Regs& regs, std::uint32_t pin, std::uint64_t entry) {
    constexpr std::uint32_t kAddressable = 120;  // 0x10 + 2 * pin + 1 must fit the 8-bit index
    if (pin >= kAddressable || pin > max_pin(regs)) {
        return false;
    }
    const auto low = static_cast<std::uint8_t>(0x10U + 2U * pin);
    regs.select(static_cast<std::uint8_t>(low + 1U));
    regs.write(static_cast<std::uint32_t>(entry >> 32U));
    regs.select(low);
    regs.write(static_cast<std::uint32_t>(entry & 0xFFFF'FFFFU));
    return true;
}

}  // namespace aios::kernel::arch::ioapic

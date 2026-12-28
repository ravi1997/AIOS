#pragma once

// ACPI soft power-off (roadmap M14.3): the FADT names the PM1 control ports and the DSDT, whose
// `\_S5` package gives the sleep type to write there. The AML is not interpreted: only the one
// `Name (\_S5, Package () { a, b, ... })` pattern firmware uses for it is read, within the DSDT's
// checked length. Header-only and hardware-free, like acpi.hpp.

#include <cstddef>
#include <cstdint>
#include <expected>

#include "aios/kernel/acpi/acpi.hpp"

namespace aios::kernel::acpi {

struct Fadt {
    std::uint32_t pm1a_control = 0;  ///< PM1a_CNT_BLK I/O port
    std::uint32_t pm1b_control = 0;  ///< 0 when the machine has no PM1b block
    std::uint32_t smi_command = 0;   ///< 0 when the machine is always in ACPI mode
    std::uint8_t acpi_enable = 0;    ///< what to write to smi_command to enter ACPI mode
    std::uint64_t dsdt = 0;
};

struct SleepType {
    std::uint8_t a = 0;  ///< SLP_TYPa
    std::uint8_t b = 0;  ///< SLP_TYPb
};

/// Everything a power-off needs: write pm1_sleep_value(sleep_type_a) to pm1a_control, and
/// pm1_sleep_value(sleep_type_b) to pm1b_control when there is one.
struct PowerOff {
    std::uint16_t pm1a_control = 0;
    std::uint16_t pm1b_control = 0;
    std::uint8_t sleep_type_a = 0;
    std::uint8_t sleep_type_b = 0;
    std::uint16_t smi_command = 0;
    std::uint8_t acpi_enable = 0;
};

/// SLP_TYP in bits 10..12 and SLP_EN (bit 13) of a PM1 control register.
constexpr std::uint16_t pm1_sleep_value(std::uint8_t sleep_type) noexcept {
    return static_cast<std::uint16_t>(((sleep_type & 7U) << 10) | (1U << 13));
}

/// SCI_EN (bit 0) of PM1 control: set once the machine is in ACPI mode.
inline constexpr std::uint16_t kSciEnable = 1;

template <class Env>
std::expected<Fadt, AcpiError> read_fadt(Tables<Env>& tables) {
    auto t = tables.find("FACP");
    if (!t) {
        return std::unexpected(t.error());
    }
    constexpr std::size_t kPm1bControlEnd = 72;
    if (t->length < kPm1bControlEnd) {
        return std::unexpected(AcpiError::BadTable);
    }
    const std::byte* p = tables.bytes(*t);
    if (p == nullptr) {
        return std::unexpected(AcpiError::Unmappable);
    }
    Fadt f;
    f.dsdt = detail::read<std::uint32_t>(p + 40);
    f.smi_command = detail::read<std::uint32_t>(p + 48);
    f.acpi_enable = std::to_integer<std::uint8_t>(p[52]);
    f.pm1a_control = detail::read<std::uint32_t>(p + 64);
    f.pm1b_control = detail::read<std::uint32_t>(p + 68);
    constexpr std::size_t kXDsdtEnd = 148;
    if (t->length >= kXDsdtEnd) {
        if (const auto x = detail::read<std::uint64_t>(p + 140); x != 0) {
            f.dsdt = x;
        }
    }
    // TODO(roadmap M14.3): the X_PM1x_CNT_BLK generic addresses, for firmware that leaves the
    // 32-bit port fields zero.
    return f;
}

/// SLP_TYPa and SLP_TYPb from the `\_S5` package in `aml` (a DSDT body). NotFound when there is
/// none; BadTable when the package is cut off or its first two elements are not small integers.
inline std::expected<SleepType, AcpiError> s5_sleep_type(const std::byte* aml, std::size_t len) {
    auto at = [&](std::size_t i) { return std::to_integer<std::uint8_t>(aml[i]); };
    constexpr std::uint8_t kNameOp = 0x08;
    constexpr std::uint8_t kRootChar = 0x5C;
    constexpr std::uint8_t kPackageOp = 0x12;
    for (std::size_t i = 1; i + 4 <= len; ++i) {
        if (at(i) != '_' || at(i + 1) != 'S' || at(i + 2) != '5' || at(i + 3) != '_') {
            continue;
        }
        const bool named = at(i - 1) == kNameOp || (i >= 2 && at(i - 1) == kRootChar && at(i - 2) == kNameOp);
        if (!named) {
            continue;
        }
        std::size_t k = i + 4;
        if (k >= len || at(k) != kPackageOp) {
            return std::unexpected(AcpiError::BadTable);
        }
        ++k;
        if (k >= len) {
            return std::unexpected(AcpiError::BadTable);
        }
        k += 1U + static_cast<std::size_t>(at(k) >> 6U);  // PkgLength: lead byte plus 0..3 more
        ++k;                                              // NumElements
        std::uint8_t values[2] = {};
        for (std::uint8_t& v : values) {
            if (k >= len) {
                return std::unexpected(AcpiError::BadTable);
            }
            const std::uint8_t op = at(k++);
            if (op == 0x00 || op == 0x01) {  // ZeroOp, OneOp
                v = op;
            } else if (op == 0x0A) {  // BytePrefix
                if (k >= len || at(k) > 7) {
                    return std::unexpected(AcpiError::BadTable);
                }
                v = at(k++);
            } else {
                return std::unexpected(AcpiError::BadTable);
            }
        }
        return SleepType{.a = values[0], .b = values[1]};
    }
    return std::unexpected(AcpiError::NotFound);
}

/// The power-off plan from the FADT and the DSDT's `\_S5`. BadTable when the FADT names no PM1a
/// control port, a port does not fit 16 bits, or the DSDT pointer leads elsewhere.
template <class Env>
std::expected<PowerOff, AcpiError> power_off_plan(Tables<Env>& tables) {
    auto f = read_fadt(tables);
    if (!f) {
        return std::unexpected(f.error());
    }
    if (f->pm1a_control == 0 || f->pm1a_control > 0xFFFF || f->pm1b_control > 0xFFFF || f->smi_command > 0xFFFF) {
        return std::unexpected(AcpiError::BadTable);
    }
    auto dsdt = tables.table_at(f->dsdt, "DSDT");
    if (!dsdt) {
        return std::unexpected(dsdt.error());
    }
    const std::byte* p = tables.bytes(*dsdt);
    if (p == nullptr) {
        return std::unexpected(AcpiError::Unmappable);
    }
    auto s5 = s5_sleep_type(p + detail::kHeaderSize, dsdt->length - detail::kHeaderSize);
    if (!s5) {
        return std::unexpected(s5.error());
    }
    return PowerOff{.pm1a_control = static_cast<std::uint16_t>(f->pm1a_control),
                    .pm1b_control = static_cast<std::uint16_t>(f->pm1b_control),
                    .sleep_type_a = s5->a,
                    .sleep_type_b = s5->b,
                    .smi_command = static_cast<std::uint16_t>(f->smi_command),
                    .acpi_enable = f->acpi_enable};
}

}  // namespace aios::kernel::acpi

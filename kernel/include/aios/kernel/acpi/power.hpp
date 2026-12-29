#pragma once

// ACPI soft power-off (roadmap M14.3): the FADT names the PM1 control ports and the DSDT, whose
// `\_S5` package gives the sleep type to write there. The AML is not interpreted: only the one
// `Name (\_S5, Package () { a, b, ... })` pattern firmware uses for it is read, within the DSDT's
// checked length. Header-only and hardware-free, like acpi.hpp.

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>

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

/// SLP_TYP and SLP_EN, the PM1 control bits a sleep request sets.
inline constexpr std::uint16_t kSleepBits = (7U << 10) | (1U << 13);

/// SCI_EN (bit 0) of PM1 control: set once the machine is in ACPI mode.
inline constexpr std::uint16_t kSciEnable = 1;

enum class PowerOffResult : std::uint8_t {
    Written,        ///< the sleep control writes were issued
    NotInAcpiMode,  ///< SCI_EN stayed clear: nothing was written to PM1 control
};

/// Carries out `plan` through `ports` (inw, outw, outb, pause). Enters ACPI mode through the SMI
/// command when SCI_EN is clear, waits a bounded time for it, and writes the PM1 sleep control only
/// once SCI_EN is set. On real hardware a Written result does not return; the caller treats a
/// return either way as a failed power-off.
template <class Ports>
PowerOffResult power_off(const PowerOff& plan, Ports& ports) {
    // A control bit may live in either block; the one that lacks it reads it as zero.
    auto in_acpi_mode = [&] {
        std::uint16_t bits = ports.inw(plan.pm1a_control);
        if (plan.pm1b_control != 0) {
            bits = static_cast<std::uint16_t>(bits | ports.inw(plan.pm1b_control));
        }
        return (bits & kSciEnable) != 0;
    };
    if (!in_acpi_mode() && plan.smi_command != 0 && plan.acpi_enable != 0) {
        ports.outb(plan.smi_command, plan.acpi_enable);
        for (int i = 0; i < 1'000'000 && !in_acpi_mode(); ++i) {
            ports.pause();
        }
    }
    if (!in_acpi_mode()) {
        return PowerOffResult::NotInAcpiMode;
    }
    // Each block keeps its own other control bits (SCI_EN above all); only SLP_TYP and SLP_EN change.
    auto sleep = [&](std::uint16_t port, std::uint8_t type) {
        const auto kept = static_cast<std::uint16_t>(ports.inw(port) & ~kSleepBits);
        ports.outw(port, static_cast<std::uint16_t>(kept | pm1_sleep_value(type)));
    };
    const std::uint16_t pm1b = plan.pm1b_control;
    sleep(plan.pm1a_control, plan.sleep_type_a);
    if (pm1b != 0) {
        sleep(pm1b, plan.sleep_type_b);
    }
    return PowerOffResult::Written;
}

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

/// SLP_TYPa and SLP_TYPb from the `\_S5` package in `aml` (a DSDT body), found by walking the
/// AML's terms: Scope and Device bodies are walked into, and names are resolved against the
/// scope that declares them, and Method, If, Buffer, Field and the like are stepped over whole, so bytes inside them
/// never match. NotFound when there is none; BadTable when the package is cut off, its first two
/// elements are not integers from 0 to 7, the AML declares \_S5 twice, or the walk meets a
/// top-level term it cannot step over before finding it. A term it cannot step over inside a
/// Scope or Device ends the walk of that body only. Wherever the walk stops early, the bytes it
/// leaves unexamined must not spell `_S5_`: otherwise a second declaration may hide there and the
/// result is BadTable. OperationRegion offsets and lengths may be
/// constants or object names; expressions and method calls with arguments are not stepped over.
/// The \_S5 package must end inside the scope that declares it.
inline std::expected<SleepType, AcpiError> s5_sleep_type(const std::byte* aml, std::size_t len) {
    auto at = [&](std::size_t i) { return std::to_integer<std::uint8_t>(aml[i]); };
    constexpr std::uint8_t kNameOp = 0x08;
    constexpr std::uint8_t kRootChar = 0x5C;
    constexpr std::uint8_t kPackageOp = 0x12;
    // The package after a NameOp `_S5_` at i, read only within its own PkgLength and before
    // `limit`, the end of the scope that holds it.
    auto parse = [&](std::size_t i, std::size_t limit) -> std::expected<SleepType, AcpiError> {
        std::size_t k = i + 4;
        if (k >= limit || at(k) != kPackageOp) {
            return std::unexpected(AcpiError::BadTable);
        }
        ++k;
        // PkgLength counts from its own first byte: bits 7..6 of the lead byte say how many more
        // bytes follow; with none, bits 5..0 are the length, else bits 3..0 are its low nibble.
        const std::size_t package = k;
        if (k >= limit) {
            return std::unexpected(AcpiError::BadTable);
        }
        const std::uint8_t lead = at(k++);
        const std::size_t extra = lead >> 6U;
        std::size_t length = extra == 0 ? (lead & 0x3FU) : (lead & 0x0FU);
        for (std::size_t b = 0; b < extra; ++b) {
            if (k >= limit) {
                return std::unexpected(AcpiError::BadTable);
            }
            length |= static_cast<std::size_t>(at(k++)) << (4U + 8U * b);
        }
        if (length > limit - package) {
            return std::unexpected(AcpiError::BadTable);
        }
        const std::size_t end = package + length;
        if (k >= end || at(k++) < 2) {  // NumElements: SLP_TYPa and SLP_TYPb at least
            return std::unexpected(AcpiError::BadTable);
        }
        std::uint8_t values[2] = {};
        for (std::uint8_t& v : values) {
            if (k >= end) {
                return std::unexpected(AcpiError::BadTable);
            }
            const std::uint8_t op = at(k++);
            if (op == 0x00 || op == 0x01) {  // ZeroOp, OneOp
                v = op;
            } else if (op == 0x0A || op == 0x0B || op == 0x0C || op == 0x0E) {  // Byte/Word/DWord/QWordPrefix
                const std::size_t width = op == 0x0A ? 1 : op == 0x0B ? 2 : op == 0x0C ? 4 : 8;
                if (width > end - k) {
                    return std::unexpected(AcpiError::BadTable);
                }
                std::uint64_t value = 0;
                for (std::size_t b = 0; b < width; ++b) {
                    value |= std::uint64_t{at(k + b)} << (8U * b);
                }
                k += width;
                if (value > 7) {
                    return std::unexpected(AcpiError::BadTable);
                }
                v = static_cast<std::uint8_t>(value);
            } else {
                return std::unexpected(AcpiError::BadTable);
            }
        }
        return SleepType{.a = values[0], .b = values[1]};
    };
    // The walk over the AML's terms. Each scope's `level` is how many NameSegs it lies below the
    // root (0 is the root), or kUnknownLevel; a name declares \_S5 when it resolves to the root's
    // `_S5_` from there (`\_S5_` anywhere, `_S5_` in the root, `^_S5_` one level down, ...).
    constexpr int kUnknownLevel = -1;
    std::size_t found = 0;
    std::optional<SleepType> s5;
    bool bad = false;
    auto pkg_end = [&](std::size_t k) -> std::optional<std::size_t> {  // PkgLength at k: its end
        if (k >= len) {
            return std::nullopt;
        }
        const std::uint8_t lead = at(k);
        const std::size_t extra = lead >> 6U;
        std::size_t length = extra == 0 ? (lead & 0x3FU) : (lead & 0x0FU);
        for (std::size_t b = 0; b < extra; ++b) {
            if (k + 1 + b >= len) {
                return std::nullopt;
            }
            length |= static_cast<std::size_t>(at(k + 1 + b)) << (4U + 8U * b);
        }
        if (length < 1 + extra || length > len - k) {
            return std::nullopt;
        }
        return k + length;
    };
    // A NameString at k: where it ends, and whether it names \_S5_ from a scope that is (or is
    // not) the root. Prefixes: '\' (root), '^' (parent); then a NameSeg, DualNamePrefix,
    // MultiNamePrefix or NullName.
    struct Name {
        std::size_t end;
        bool rooted;
        std::size_t carets;  // '^' prefixes
        std::size_t segments;
        std::size_t last;  // where the last NameSeg starts
    };
    auto name = [&](std::size_t k, std::size_t limit) -> std::optional<Name> {
        Name n{.end = k, .rooted = false, .carets = 0, .segments = 0, .last = k};
        if (k < limit && at(k) == kRootChar) {
            n.rooted = true;
            ++k;
        } else {
            while (k < limit && at(k) == '^') {
                ++n.carets;
                ++k;
            }
        }
        if (k >= limit) {
            return std::nullopt;
        }
        if (at(k) == 0x00) {  // NullName
            n.end = k + 1;
            return n;
        }
        if (at(k) == 0x2E) {  // DualNamePrefix
            n.segments = 2;
            ++k;
        } else if (at(k) == 0x2F) {  // MultiNamePrefix, SegCount
            if (k + 1 >= limit) {
                return std::nullopt;
            }
            n.segments = at(k + 1);
            k += 2;
        } else {
            n.segments = 1;
        }
        if (n.segments * 4 > limit - k) {
            return std::nullopt;
        }
        n.last = k + (n.segments == 0 ? 0 : (n.segments - 1) * 4);
        n.end = k + n.segments * 4;
        return n;
    };
    // The level of the scope a name lies in, plus its own segments: where it resolves from `level`.
    auto resolve = [&](const Name& n, int level) {
        if (n.rooted) {
            return static_cast<int>(n.segments);
        }
        if (level == kUnknownLevel || n.carets > static_cast<std::size_t>(level)) {
            return kUnknownLevel;
        }
        return level - static_cast<int>(n.carets) + static_cast<int>(n.segments);
    };
    auto is_s5 = [&](const Name& n, int level) {
        return n.segments == 1 && resolve(n, level) == 1 && at(n.last) == '_' && at(n.last + 1) == 'S' &&
               at(n.last + 2) == '5' && at(n.last + 3) == '_';
    };
    // A constant DataRefObject or TermArg at k (integers, strings, Buffer, Package): its end.
    auto data = [&](std::size_t k, std::size_t limit) -> std::optional<std::size_t> {
        if (k >= limit) {
            return std::nullopt;
        }
        const std::uint8_t op = at(k);
        if (op == 0x00 || op == 0x01 || op == 0xFF) {  // Zero, One, Ones
            return k + 1;
        }
        if (op == 0x0A || op == 0x0B || op == 0x0C || op == 0x0E) {
            const std::size_t width = op == 0x0A ? 1 : op == 0x0B ? 2 : op == 0x0C ? 4 : 8;
            return width < limit - k ? std::optional<std::size_t>{k + 1 + width} : std::nullopt;
        }
        if (op == 0x0D) {  // String: bytes up to a NUL
            for (std::size_t i = k + 1; i < limit; ++i) {
                if (at(i) == 0x00) {
                    return i + 1;
                }
            }
            return std::nullopt;
        }
        if (op == 0x11 || op == 0x12 || op == 0x13) {  // Buffer, Package, VarPackage
            return pkg_end(k + 1);
        }
        return std::nullopt;
    };
    // A TermArg that is a constant or names an object (a NameString: '\\', '^', a lead name
    // character, DualNamePrefix or MultiNamePrefix). A name is taken as a reference with no
    // arguments: a method call with arguments, or an expression such as Add, is not stepped over.
    auto operand = [&](std::size_t k, std::size_t limit) -> std::optional<std::size_t> {
        if (k >= limit) {
            return std::nullopt;
        }
        const std::uint8_t c = at(k);
        if (c == kRootChar || c == '^' || c == '_' || (c >= 'A' && c <= 'Z') || c == 0x2E || c == 0x2F) {
            const auto n = name(k, limit);
            return n ? std::optional<std::size_t>{n->end} : std::nullopt;
        }
        return data(k, limit);
    };
    // Where the walk stops early at k, the bytes up to `limit` are unexamined: if any of them
    // spell `_S5_`, a declaration may hide there, so \_S5 cannot be called unique (BadTable).
    auto stop = [&](std::size_t k, std::size_t limit) {
        for (std::size_t i = k; i + 4 <= limit; ++i) {
            if (at(i) == '_' && at(i + 1) == 'S' && at(i + 2) == '5' && at(i + 3) == '_') {
                bad = true;
                break;
            }
        }
        return false;
    };
    // The terms in [k, limit). Returns false when it met a term it cannot step over; the caller
    // then skips the rest of that scope (at the root, the walk ends there).
    auto walk = [&](auto& self, std::size_t k, std::size_t limit, int level, int depth) -> bool {
        while (k < limit && !bad) {
            const std::uint8_t op = at(k);
            std::optional<std::size_t> next;
            if (op == kNameOp) {
                const auto n = name(k + 1, limit);
                if (!n) {
                    return stop(k, limit);
                }
                if (is_s5(*n, level)) {
                    ++found;
                    auto parsed = parse(n->end - 4, limit);
                    if (!parsed) {
                        bad = true;
                        return false;
                    }
                    s5 = *parsed;
                }
                next = data(n->end, limit);
            } else if (op == 0x10 && depth < 16) {  // Scope: PkgLength NameString TermList
                const auto end = pkg_end(k + 1);
                if (!end || *end > limit) {
                    bad = true;
                    return false;
                }
                std::size_t body = k + 2 + (at(k + 1) >> 6U);
                const auto n = name(body, *end);
                if (!n) {
                    return stop(k, limit);
                }
                self(self, n->end, *end, resolve(*n, level), depth + 1);
                next = end;
            } else if (op == 0x14 || op == 0x11 || op == 0x12 || op == 0x13 || op == 0xA0 || op == 0xA1 ||
                       op == 0xA2) {  // Method, Buffer, Package, VarPackage, If, Else, While
                next = pkg_end(k + 1);
            } else if (op == 0x15) {  // External: NameString ObjectType ArgumentCount
                const auto n = name(k + 1, limit);
                next = n ? std::optional<std::size_t>{n->end + 2} : std::nullopt;
            } else if (op == 0x06) {  // Alias: NameString NameString
                const auto from = name(k + 1, limit);
                const auto to = from ? name(from->end, limit) : std::nullopt;
                next = to ? std::optional<std::size_t>{to->end} : std::nullopt;
            } else if (op == 0x5B && k + 1 < limit) {
                const std::uint8_t ext = at(k + 1);
                if (ext == 0x82 && depth < 16) {  // Device: PkgLength NameString TermList
                    const auto end = pkg_end(k + 2);
                    if (!end || *end > limit) {
                        bad = true;
                        return false;
                    }
                    const auto n = name(k + 3 + (at(k + 2) >> 6U), *end);
                    if (n) {
                        self(self, n->end, *end, resolve(*n, level), depth + 1);
                    }
                    next = end;
                } else if (ext == 0x81 || ext == 0x83 || ext == 0x84 || ext == 0x85 || ext == 0x86 ||
                           ext == 0x87) {  // Field, Processor, PowerResource, ThermalZone, IndexField, BankField
                    next = pkg_end(k + 2);
                } else if (ext == 0x80) {  // OperationRegion: NameString RegionSpace Offset Length
                    const auto n = name(k + 2, limit);
                    const auto offset = n ? operand(n->end + 1, limit) : std::nullopt;
                    next = offset ? operand(*offset, limit) : std::nullopt;
                } else if (ext == 0x01) {  // Mutex: NameString SyncFlags
                    const auto n = name(k + 2, limit);
                    next = n ? std::optional<std::size_t>{n->end + 1} : std::nullopt;
                } else if (ext == 0x02) {  // Event: NameString
                    const auto n = name(k + 2, limit);
                    next = n ? std::optional<std::size_t>{n->end} : std::nullopt;
                }
            }
            if (!next || *next > limit) {
                return stop(k, limit);
            }
            k = *next;
        }
        return true;
    };
    const bool complete = walk(walk, 0, len, 0, 0);
    // A walk that stopped at a top-level term it cannot step over, before any \_S5, cannot say
    // there is none.
    if (bad || found > 1 || (!s5 && !complete)) {
        return std::unexpected(AcpiError::BadTable);
    }
    if (!s5) {
        return std::unexpected(AcpiError::NotFound);
    }
    return *s5;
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

/// Generic address space ids (ACPI 5.2.3.2) the reset register may use.
inline constexpr std::uint8_t kSystemMemory = 0;
inline constexpr std::uint8_t kSystemIo = 1;

/// The FADT's RESET_REG and RESET_VALUE: writing `value` to it resets the machine.
struct ResetRegister {
    std::uint8_t space = kSystemIo;
    std::uint64_t address = 0;
    std::uint8_t value = 0;
};

/// The reset register, when the FADT has one (RESET_REG_SUP, flag bit 10) and it is an 8-bit
/// register at offset 0, as the specification requires; nullopt otherwise.
template <class Env>
std::expected<std::optional<ResetRegister>, AcpiError> read_reset_register(Tables<Env>& tables) {
    auto t = tables.find("FACP");
    if (!t) {
        return std::unexpected(t.error());
    }
    constexpr std::size_t kResetValueEnd = 129;
    if (t->length < kResetValueEnd) {
        return std::optional<ResetRegister>{};  // an ACPI 1.0 FADT has no reset register
    }
    const std::byte* p = tables.bytes(*t);
    if (p == nullptr) {
        return std::unexpected(AcpiError::Unmappable);
    }
    constexpr std::uint32_t kResetRegSup = 1U << 10;
    const auto flags = detail::read<std::uint32_t>(p + 112);
    const auto width = std::to_integer<std::uint8_t>(p[117]);
    const auto offset = std::to_integer<std::uint8_t>(p[118]);
    if ((flags & kResetRegSup) == 0 || width != 8 || offset != 0) {
        return std::optional<ResetRegister>{};
    }
    return std::optional<ResetRegister>{ResetRegister{.space = std::to_integer<std::uint8_t>(p[116]),
                                                      .address = detail::read<std::uint64_t>(p + 120),
                                                      .value = std::to_integer<std::uint8_t>(p[128])}};
}

/// Resets the machine through `ports` (inb, outb, pause, falling_back, write_memory): the ACPI
/// reset register when it is an I/O port or memory (`write_memory(address, value)` maps the
/// register and writes it, or returns false when it cannot), then, if the machine is still running, the keyboard
/// controller's reset line (0xFE to port 0x64, once its input buffer is empty). `falling_back()` is called between the
/// two, so a caller can tell which one reset the machine. Returns only if neither took.
template <class Ports>
void reboot(const std::optional<ResetRegister>& reset, Ports& ports) {
    auto settle = [&] {
        for (int i = 0; i < 1'000'000; ++i) {
            ports.pause();
        }
    };
    if (reset && reset->space == kSystemIo && reset->address <= 0xFFFF) {
        ports.outb(static_cast<std::uint16_t>(reset->address), reset->value);
        settle();
        ports.falling_back();
    } else if (reset && reset->space == kSystemMemory && ports.write_memory(reset->address, reset->value)) {
        settle();
        ports.falling_back();
    }
    constexpr std::uint16_t kControllerStatus = 0x64;
    constexpr std::uint8_t kInputFull = 1U << 1;
    constexpr std::uint8_t kPulseReset = 0xFE;
    for (int i = 0; i < 1'000'000; ++i) {
        if ((ports.inb(kControllerStatus) & kInputFull) == 0) {
            ports.outb(kControllerStatus, kPulseReset);
            settle();
            return;
        }
        ports.pause();
    }
}

}  // namespace aios::kernel::acpi

#pragma once

// ACPI table discovery: from the RSDP to the XSDT (or RSDT) to a table by signature, with every
// checksum and length checked, and a MADT reader for the CPUs and interrupt controllers it lists.
// Firmware tables are untrusted input: nothing is read outside a table's checked length.
// Header-only and hardware-free: `Env` maps a physical range to readable bytes (the HHDM in the
// kernel, a buffer in tests), so the parser is unit-tested on the host.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <string_view>

namespace aios::kernel::acpi {

enum class AcpiError : std::uint8_t {
    BadRsdp,     ///< wrong signature or checksum
    BadTable,    ///< a table's checksum or length is wrong
    NotFound,    ///< no table with that signature
    Unmappable,  ///< Env could not map the range
};

struct TableRef {
    std::uint64_t phys = 0;
    std::uint32_t length = 0;
};

inline constexpr std::size_t kMaxCpus = 64;
inline constexpr std::size_t kMaxIoApics = 8;
inline constexpr std::size_t kMaxOverrides = 16;

struct IoApic {
    std::uint8_t id = 0;
    std::uint32_t address = 0;
    std::uint32_t gsi_base = 0;
};

struct InterruptOverride {
    std::uint8_t source = 0;  ///< ISA IRQ
    std::uint32_t gsi = 0;
    std::uint16_t flags = 0;  ///< polarity and trigger mode
};

/// What the MADT says about this machine. Entries beyond the fixed capacities are counted in
/// `dropped` rather than stored.
struct Madt {
    std::uint32_t lapic_address = 0;
    std::array<std::uint8_t, kMaxCpus> cpu_apic_ids{};
    std::size_t cpu_count = 0;
    std::array<IoApic, kMaxIoApics> io_apics{};
    std::size_t io_apic_count = 0;
    std::array<InterruptOverride, kMaxOverrides> overrides{};
    std::size_t override_count = 0;
    std::size_t dropped = 0;
};

namespace detail {

template <class T>
T read(const std::byte* p) noexcept {
    T v{};
    std::memcpy(&v, p, sizeof v);
    return v;
}

inline bool sums_to_zero(const std::byte* p, std::size_t n) noexcept {
    std::uint8_t sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        sum = static_cast<std::uint8_t>(sum + std::to_integer<std::uint8_t>(p[i]));
    }
    return sum == 0;
}

inline bool signature_is(const std::byte* p, std::string_view sig) noexcept {
    return std::memcmp(p, sig.data(), sig.size()) == 0;
}

inline constexpr std::size_t kHeaderSize = 36;

}  // namespace detail

template <class Env>
class Tables {
public:
    /// Checks the RSDP at `rsdp_phys` and remembers its root table (XSDT when revision >= 2).
    static std::expected<Tables, AcpiError> open(Env env, std::uint64_t rsdp_phys) {
        const std::byte* r = env.map(rsdp_phys, 20);
        if (r == nullptr) {
            return std::unexpected(AcpiError::Unmappable);
        }
        if (!detail::signature_is(r, "RSD PTR ") || !detail::sums_to_zero(r, 20)) {
            return std::unexpected(AcpiError::BadRsdp);
        }
        const auto revision = std::to_integer<std::uint8_t>(r[15]);
        if (revision >= 2) {
            const std::byte* x = env.map(rsdp_phys, 36);
            if (x == nullptr) {
                return std::unexpected(AcpiError::Unmappable);
            }
            const auto length = detail::read<std::uint32_t>(x + 20);
            if (length < 36 || !detail::sums_to_zero(x, 36)) {
                return std::unexpected(AcpiError::BadRsdp);
            }
            return Tables(std::move(env), detail::read<std::uint64_t>(x + 24), 8);
        }
        return Tables(std::move(env), detail::read<std::uint32_t>(r + 16), 4);
    }

    /// The first table with `signature` (4 characters) that passes its checksum.
    std::expected<TableRef, AcpiError> find(std::string_view signature) {
        auto root = checked(root_phys_);
        if (!root) {
            return std::unexpected(root.error());
        }
        const std::byte* body = env_.map(root->phys, root->length);
        if (body == nullptr) {
            return std::unexpected(AcpiError::Unmappable);
        }
        const std::size_t entries = (root->length - detail::kHeaderSize) / entry_size_;
        for (std::size_t i = 0; i < entries; ++i) {
            const std::byte* e = body + detail::kHeaderSize + i * entry_size_;
            const std::uint64_t phys =
                entry_size_ == 8 ? detail::read<std::uint64_t>(e) : detail::read<std::uint32_t>(e);
            const std::byte* h = env_.map(phys, detail::kHeaderSize);
            if (h == nullptr || !detail::signature_is(h, signature)) {
                continue;
            }
            if (auto table = checked(phys); table) {
                return table;
            }
        }
        return std::unexpected(AcpiError::NotFound);
    }

    /// The table at `phys` (one a table points to, such as the FADT's DSDT), checked like find()'s
    /// and refused as BadTable unless its signature is `signature`.
    std::expected<TableRef, AcpiError> table_at(std::uint64_t phys, std::string_view signature) {
        const std::byte* h = env_.map(phys, detail::kHeaderSize);
        if (h == nullptr) {
            return std::unexpected(AcpiError::Unmappable);
        }
        if (!detail::signature_is(h, signature)) {
            return std::unexpected(AcpiError::BadTable);
        }
        return checked(phys);
    }

    /// Bytes of a table found by find(), header included.
    const std::byte* bytes(TableRef t) { return env_.map(t.phys, t.length); }

    std::expected<Madt, AcpiError> madt() {
        auto t = find("APIC");
        if (!t) {
            return std::unexpected(t.error());
        }
        constexpr std::size_t kFixed = detail::kHeaderSize + 8;  // local APIC address, flags
        if (t->length < kFixed) {
            return std::unexpected(AcpiError::BadTable);
        }
        const std::byte* p = bytes(*t);
        if (p == nullptr) {
            return std::unexpected(AcpiError::Unmappable);
        }
        Madt m;
        m.lapic_address = detail::read<std::uint32_t>(p + detail::kHeaderSize);
        for (std::size_t at = kFixed; at + 2 <= t->length;) {
            const auto type = std::to_integer<std::uint8_t>(p[at]);
            const auto len = std::to_integer<std::uint8_t>(p[at + 1]);
            if (len < 2 || at + len > t->length) {
                return std::unexpected(AcpiError::BadTable);
            }
            add_entry(m, type, p + at, len);
            at += len;
        }
        return m;
    }

private:
    Tables(Env env, std::uint64_t root, std::size_t entry_size)
        : env_(std::move(env)), root_phys_(root), entry_size_(entry_size) {}

    std::expected<TableRef, AcpiError> checked(std::uint64_t phys) {
        const std::byte* h = env_.map(phys, detail::kHeaderSize);
        if (h == nullptr) {
            return std::unexpected(AcpiError::Unmappable);
        }
        const auto length = detail::read<std::uint32_t>(h + 4);
        if (length < detail::kHeaderSize) {
            return std::unexpected(AcpiError::BadTable);
        }
        const std::byte* all = env_.map(phys, length);
        if (all == nullptr) {
            return std::unexpected(AcpiError::Unmappable);
        }
        if (!detail::sums_to_zero(all, length)) {
            return std::unexpected(AcpiError::BadTable);
        }
        return TableRef{.phys = phys, .length = length};
    }

    static void add_entry(Madt& m, std::uint8_t type, const std::byte* e, std::uint8_t len) noexcept {
        constexpr std::uint8_t kLocalApic = 0;
        constexpr std::uint8_t kIoApic = 1;
        constexpr std::uint8_t kOverride = 2;
        if (type == kLocalApic && len >= 8) {
            const auto flags = detail::read<std::uint32_t>(e + 4);
            if ((flags & 1U) == 0) {
                return;  // disabled and not online-capable
            }
            if (m.cpu_count < kMaxCpus) {
                m.cpu_apic_ids[m.cpu_count++] = std::to_integer<std::uint8_t>(e[3]);
            } else {
                ++m.dropped;
            }
        } else if (type == kIoApic && len >= 12) {
            if (m.io_apic_count < kMaxIoApics) {
                m.io_apics[m.io_apic_count++] = IoApic{.id = std::to_integer<std::uint8_t>(e[2]),
                                                       .address = detail::read<std::uint32_t>(e + 4),
                                                       .gsi_base = detail::read<std::uint32_t>(e + 8)};
            } else {
                ++m.dropped;
            }
        } else if (type == kOverride && len >= 10) {
            if (m.override_count < kMaxOverrides) {
                m.overrides[m.override_count++] = InterruptOverride{.source = std::to_integer<std::uint8_t>(e[3]),
                                                                    .gsi = detail::read<std::uint32_t>(e + 4),
                                                                    .flags = detail::read<std::uint16_t>(e + 8)};
            } else {
                ++m.dropped;
            }
        }
    }

    Env env_;
    std::uint64_t root_phys_ = 0;
    std::size_t entry_size_ = 8;
};

}  // namespace aios::kernel::acpi

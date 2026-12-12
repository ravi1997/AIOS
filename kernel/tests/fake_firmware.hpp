#pragma once

// Synthetic ACPI firmware for hosted tests: a byte buffer standing in for physical memory, with
// helpers to lay out an RSDP, an XSDT and tables with correct checksums.

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string_view>
#include <vector>

namespace aios::kernel::testing {

// Fake physical memory: 64 KiB where physical address p is memory[p].
struct Firmware {
    std::vector<std::byte> memory = std::vector<std::byte>(0x10000);

    struct Env {
        Firmware* fw;
        const std::byte* map(std::uint64_t phys, std::uint64_t len) const {
            return phys + len <= fw->memory.size() ? fw->memory.data() + phys : nullptr;
        }
    };
    Env env() { return Env{this}; }

    template <class T>
    void put(std::uint64_t at, T v) {
        std::memcpy(memory.data() + at, &v, sizeof v);
    }
    void put_sig(std::uint64_t at, std::string_view s) { std::memcpy(memory.data() + at, s.data(), s.size()); }
    void fix_checksum(std::uint64_t at, std::uint64_t len, std::uint64_t checksum_at) {
        memory[checksum_at] = std::byte{0};
        std::uint8_t sum = 0;
        for (std::uint64_t i = 0; i < len; ++i) {
            sum = static_cast<std::uint8_t>(sum + std::to_integer<std::uint8_t>(memory[at + i]));
        }
        memory[checksum_at] = std::byte{static_cast<std::uint8_t>(0x100 - sum)};
    }

    /// A table header with `body` bytes after it; returns where the body starts.
    std::uint64_t table(std::uint64_t at, std::string_view sig, std::uint32_t body) {
        put_sig(at, sig);
        put<std::uint32_t>(at + 4, 36 + body);
        return at + 36;
    }
    void seal(std::uint64_t at) {
        std::uint32_t len = 0;
        std::memcpy(&len, memory.data() + at + 4, 4);
        fix_checksum(at, len, at + 9);
    }

    /// RSDP v2 at 0x100 -> XSDT at 0x1000 listing the given tables.
    void rsdp_v2(std::initializer_list<std::uint64_t> tables) {
        put_sig(0x100, "RSD PTR ");
        memory[0x100 + 15] = std::byte{2};
        put<std::uint32_t>(0x100 + 20, 36);
        put<std::uint64_t>(0x100 + 24, 0x1000);
        fix_checksum(0x100, 20, 0x100 + 8);
        fix_checksum(0x100, 36, 0x100 + 32);
        const std::uint64_t body = table(0x1000, "XSDT", static_cast<std::uint32_t>(8 * tables.size()));
        std::uint64_t i = 0;
        for (std::uint64_t t : tables) {
            put<std::uint64_t>(body + 8 * i++, t);
        }
        seal(0x1000);
    }
};

}  // namespace aios::kernel::testing

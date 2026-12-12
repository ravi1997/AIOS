#include "aios/kernel/acpi/acpi.hpp"

#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

using namespace aios::kernel::acpi;

namespace {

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

// A MADT at 0x2000: two enabled CPUs, one disabled, one I/O APIC, one override.
void madt(Firmware& fw) {
    const std::uint64_t b = fw.table(0x2000, "APIC", 8 + 3 * 8 + 12 + 10);
    fw.put<std::uint32_t>(b, 0xFEE00000);
    std::uint64_t at = b + 8;
    for (std::uint8_t cpu = 0; cpu < 3; ++cpu) {
        fw.memory[at] = std::byte{0};
        fw.memory[at + 1] = std::byte{8};
        fw.memory[at + 3] = std::byte{cpu};
        fw.put<std::uint32_t>(at + 4, cpu == 2 ? 0U : 1U);
        at += 8;
    }
    fw.memory[at] = std::byte{1};
    fw.memory[at + 1] = std::byte{12};
    fw.memory[at + 2] = std::byte{4};
    fw.put<std::uint32_t>(at + 4, 0xFEC00000);
    fw.put<std::uint32_t>(at + 8, 0);
    at += 12;
    fw.memory[at] = std::byte{2};
    fw.memory[at + 1] = std::byte{10};
    fw.memory[at + 3] = std::byte{0};
    fw.put<std::uint32_t>(at + 4, 2);
    fw.put<std::uint16_t>(at + 8, 0);
    fw.seal(0x2000);
}

}  // namespace

TEST_CASE("the MADT lists enabled CPUs, I/O APICs and interrupt overrides") {
    Firmware fw;
    madt(fw);
    fw.rsdp_v2({0x2000});
    auto tables = Tables<Firmware::Env>::open(fw.env(), 0x100).value();
    const Madt m = tables.madt().value();
    CHECK(m.lapic_address == 0xFEE00000);
    REQUIRE(m.cpu_count == 2);
    CHECK(m.cpu_apic_ids[0] == 0);
    CHECK(m.cpu_apic_ids[1] == 1);
    REQUIRE(m.io_apic_count == 1);
    CHECK(m.io_apics[0].id == 4);
    CHECK(m.io_apics[0].address == 0xFEC00000);
    REQUIRE(m.override_count == 1);
    CHECK(m.overrides[0].source == 0);
    CHECK(m.overrides[0].gsi == 2);
}

TEST_CASE("an RSDP with a bad signature or checksum is refused") {
    Firmware fw;
    fw.rsdp_v2({});
    fw.memory[0x100 + 9] ^= std::byte{1};  // OEM id byte: breaks the checksum
    CHECK(Tables<Firmware::Env>::open(fw.env(), 0x100).error() == AcpiError::BadRsdp);
    CHECK(Tables<Firmware::Env>::open(fw.env(), 0x200).error() == AcpiError::BadRsdp);
}

TEST_CASE("an ACPI 1.0 RSDP leads to the RSDT and its 32-bit entries") {
    Firmware fw;
    madt(fw);
    fw.put_sig(0x100, "RSD PTR ");
    fw.put<std::uint32_t>(0x100 + 16, 0x1000);
    fw.fix_checksum(0x100, 20, 0x100 + 8);
    const std::uint64_t body = fw.table(0x1000, "RSDT", 4);
    fw.put<std::uint32_t>(body, 0x2000);
    fw.seal(0x1000);
    auto tables = Tables<Firmware::Env>::open(fw.env(), 0x100).value();
    CHECK(tables.find("APIC").value().phys == 0x2000);
}

TEST_CASE("tables with a bad checksum, a short length or no match are not found") {
    Firmware fw;
    madt(fw);
    const std::uint64_t facp = fw.table(0x3000, "FACP", 0);
    (void)facp;
    fw.seal(0x3000);
    fw.rsdp_v2({0x3000, 0x2000});
    auto tables = Tables<Firmware::Env>::open(fw.env(), 0x100).value();
    CHECK(tables.find("FACP").value().length == 36);
    CHECK(tables.find("HPET").error() == AcpiError::NotFound);
    fw.memory[0x2000 + 40] ^= std::byte{1};
    CHECK(tables.find("APIC").error() == AcpiError::NotFound);
    fw.put<std::uint32_t>(0x1000 + 4, 10);  // XSDT shorter than its own header
    CHECK(tables.find("FACP").error() == AcpiError::BadTable);
}

TEST_CASE("a MADT entry that runs past the table is refused") {
    Firmware fw;
    madt(fw);
    fw.memory[0x2000 + 44 + 1] = std::byte{200};  // first entry claims 200 bytes
    fw.seal(0x2000);
    fw.rsdp_v2({0x2000});
    auto tables = Tables<Firmware::Env>::open(fw.env(), 0x100).value();
    CHECK(tables.madt().error() == AcpiError::BadTable);
}

TEST_CASE("tables outside mappable memory are reported, not read") {
    Firmware fw;
    fw.rsdp_v2({0xFFFF0});
    auto tables = Tables<Firmware::Env>::open(fw.env(), 0x100).value();
    CHECK(tables.find("APIC").error() == AcpiError::NotFound);
    CHECK(Tables<Firmware::Env>::open(fw.env(), 0xFFFFF).error() == AcpiError::Unmappable);
}

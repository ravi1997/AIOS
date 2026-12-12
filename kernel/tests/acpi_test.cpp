#include "aios/kernel/acpi/acpi.hpp"

#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

#include "fake_firmware.hpp"

using namespace aios::kernel::acpi;
using aios::kernel::testing::Firmware;

namespace {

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

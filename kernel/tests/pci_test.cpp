#include "aios/kernel/pci/pci.hpp"

#include <array>
#include <cstdint>
#include <map>

#include <doctest/doctest.h>

#include "fake_firmware.hpp"

using namespace aios::kernel::pci;
using aios::kernel::acpi::AcpiError;
using aios::kernel::acpi::Tables;
using aios::kernel::testing::Firmware;

namespace {

constexpr std::uint64_t kEcam = 0xB0000000;

// Configuration spaces by physical address; anything else reads as all ones (no device).
struct FakeBus {
    std::map<std::uint64_t, std::array<std::uint32_t, 1024>> spaces;
    std::array<std::uint32_t, 1024> empty{};
    std::size_t probes = 0;

    FakeBus() { empty.fill(0xFFFFFFFF); }

    void add(std::uint8_t bus, std::uint8_t dev, std::uint8_t fn, std::uint16_t vendor, std::uint16_t id,
             std::uint32_t class_reg, std::uint8_t header) {
        auto& s = spaces[config_address(EcamRegion{.base = kEcam}, bus, dev, fn)];
        s.fill(0);
        s[0] = (std::uint32_t{id} << 16) | vendor;
        s[2] = class_reg;
        s[3] = std::uint32_t{header} << 16;
    }

    const volatile std::uint32_t* config(std::uint64_t phys) {
        ++probes;
        auto it = spaces.find(phys);
        return it != spaces.end() ? it->second.data() : empty.data();
    }
};

Mcfg one_region(std::uint8_t end_bus) {
    Mcfg m;
    m.regions[0] = EcamRegion{.base = kEcam, .segment = 0, .start_bus = 0, .end_bus = end_bus};
    m.count = 1;
    return m;
}

}  // namespace

TEST_CASE("MCFG lists ECAM regions") {
    Firmware fw;
    const std::uint64_t body = fw.table(0x2000, "MCFG", 8 + 16);
    fw.put<std::uint64_t>(body + 8, kEcam);
    fw.put<std::uint16_t>(body + 16, 0);
    fw.memory[body + 18] = std::byte{0};
    fw.memory[body + 19] = std::byte{0xFF};
    fw.seal(0x2000);
    fw.rsdp_v2({0x2000});
    auto tables = Tables<Firmware::Env>::open(fw.env(), 0x100).value();
    const Mcfg m = read_mcfg(tables).value();
    REQUIRE(m.count == 1);
    CHECK(m.regions[0].base == kEcam);
    CHECK(m.regions[0].end_bus == 0xFF);
}

TEST_CASE("an MCFG with a partial entry or a reversed bus range is refused") {
    Firmware fw;
    const std::uint64_t body = fw.table(0x2000, "MCFG", 8 + 16);
    fw.put<std::uint64_t>(body + 8, kEcam);
    fw.memory[body + 18] = std::byte{5};
    fw.memory[body + 19] = std::byte{4};
    fw.seal(0x2000);
    fw.table(0x3000, "MCFG", 8 + 10);
    fw.seal(0x3000);
    fw.rsdp_v2({0x2000});
    auto reversed = Tables<Firmware::Env>::open(fw.env(), 0x100).value();
    CHECK(read_mcfg(reversed).error() == AcpiError::BadTable);
    fw.rsdp_v2({0x3000});
    auto partial = Tables<Firmware::Env>::open(fw.env(), 0x100).value();
    CHECK(read_mcfg(partial).error() == AcpiError::BadTable);
}

TEST_CASE("enumeration finds functions in bus, device, function order with their class") {
    FakeBus bus;
    bus.add(0, 0, 0, 0x8086, 0x29c0, 0x06000000, 0x00);   // host bridge
    bus.add(0, 31, 0, 0x8086, 0x2918, 0x06010000, 0x80);  // multi-function ISA bridge
    bus.add(0, 31, 2, 0x8086, 0x2922, 0x01060100, 0x00);  // its SATA function
    bus.add(1, 0, 0, 0x1af4, 0x1042, 0x01000000, 0x00);   // a virtio-blk behind bus 1
    bus.add(0, 2, 3, 0x1234, 0x1111, 0x03000000, 0x00);   // fn 3 of a single-function device: skipped
    const DeviceList list = enumerate(bus, one_region(1));
    REQUIRE(list.count == 4);
    CHECK(list.devices[0] == Device{.vendor = 0x8086, .device_id = 0x29c0, .class_code = 0x06});
    CHECK(list.devices[1].device == 31);
    CHECK(list.devices[1].header_type == 0);
    CHECK(list.devices[2].function == 2);
    CHECK(list.devices[2].subclass == 0x06);
    CHECK(list.devices[2].prog_if == 0x01);
    CHECK(list.devices[3].bus == 1);
    CHECK(list.devices[3].vendor == 0x1af4);
    CHECK(list.dropped == 0);
}

TEST_CASE("devices beyond the list capacity are counted, not stored") {
    FakeBus bus;
    for (std::uint8_t b = 0; b < 3; ++b) {
        for (std::uint8_t d = 0; d < 32; ++d) {
            bus.add(b, d, 0, 0x1234, d, 0, 0);
        }
    }
    const DeviceList list = enumerate(bus, one_region(2));
    CHECK(list.count == kMaxDevices);
    CHECK(list.dropped == 96 - kMaxDevices);
}

TEST_CASE("unmappable configuration space reads as no device") {
    struct Nothing {
        const volatile std::uint32_t* config(std::uint64_t /*phys*/) { return nullptr; }
    } env;
    CHECK(enumerate(env, one_region(0)).count == 0);
}

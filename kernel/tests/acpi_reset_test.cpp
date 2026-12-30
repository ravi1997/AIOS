#include <cstdint>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "aios/kernel/acpi/power.hpp"
#include "fake_firmware.hpp"

using namespace aios::kernel::acpi;
using aios::kernel::testing::Firmware;

namespace {

// A FADT at 0x3000 whose RESET_REG is the generic address (space, width, address) with `value`.
Tables<Firmware::Env> tables_with_reset(Firmware& fw, bool supported, std::uint8_t space, std::uint8_t width,
                                        std::uint64_t address, std::uint8_t value) {
    fw.table(0x3000, "FACP", 244 - 36);
    fw.put<std::uint32_t>(0x3000 + 112, supported ? (1U << 10) : 0U);  // Flags: RESET_REG_SUP
    fw.memory[0x3000 + 116] = std::byte{space};
    fw.memory[0x3000 + 117] = std::byte{width};
    fw.put<std::uint64_t>(0x3000 + 120, address);
    fw.memory[0x3000 + 128] = std::byte{value};
    fw.seal(0x3000);
    fw.rsdp_v2({0x3000});
    return Tables<Firmware::Env>::open(fw.env(), 0x100).value();
}

struct FakePorts {
    std::vector<std::pair<std::uint16_t, std::uint8_t>> writes;
    std::uint8_t controller_status = 0;  // bit 1: the keyboard controller's input buffer is full
    std::uint8_t inb(std::uint16_t) const { return controller_status; }
    void outb(std::uint16_t port, std::uint8_t v) { writes.emplace_back(port, v); }
    void pause() {}
    int fallbacks = 0;  // times reboot said the reset register did not take
    void falling_back() { ++fallbacks; }
    std::vector<std::pair<std::uint64_t, std::uint8_t>> memory_writes;
    bool mappable = true;  // whether the memory reset register's page can be mapped
    bool write_memory(std::uint64_t address, std::uint8_t v) {
        if (!mappable) {
            return false;
        }
        memory_writes.emplace_back(address, v);
        return true;
    }
};

}  // namespace

TEST_CASE("the FADT reset register is read only when the firmware says it is supported") {
    Firmware fw;
    auto t = tables_with_reset(fw, true, 1, 8, 0xCF9, 0x06);
    const auto reset = read_reset_register(t).value();
    REQUIRE(reset.has_value());
    CHECK(reset->space == kSystemIo);
    CHECK(reset->address == 0xCF9);
    CHECK(reset->value == 0x06);

    Firmware off;
    auto t2 = tables_with_reset(off, false, 1, 8, 0xCF9, 0x06);
    CHECK_FALSE(read_reset_register(t2).value().has_value());
}

TEST_CASE("a reset register that is not an 8-bit register is not used") {
    Firmware fw;
    auto t = tables_with_reset(fw, true, 1, 16, 0xCF9, 0x06);
    CHECK_FALSE(read_reset_register(t).value().has_value());
}

TEST_CASE("reboot writes the reset value to an I/O reset register, then tries the keyboard controller") {
    FakePorts ports;
    reboot(ResetRegister{.space = kSystemIo, .address = 0xCF9, .value = 0x06}, ports);
    REQUIRE(ports.writes.size() == 2);
    CHECK(ports.writes[0] == std::pair<std::uint16_t, std::uint8_t>{0xCF9, 0x06});
    CHECK(ports.writes[1] == std::pair<std::uint16_t, std::uint8_t>{0x64, 0xFE});
    CHECK(ports.fallbacks == 1);  // announced between the reset register and the controller
}

TEST_CASE("without a usable reset register reboot goes straight to the keyboard controller") {
    FakePorts none;
    reboot(std::nullopt, none);
    REQUIRE(none.writes.size() == 1);
    CHECK(none.writes[0] == std::pair<std::uint16_t, std::uint8_t>{0x64, 0xFE});
    CHECK(none.fallbacks == 0);  // nothing was tried before the controller

    FakePorts pci;  // a reset register in PCI configuration space (2) is not used
    reboot(ResetRegister{.space = 2, .address = 0x1F0064, .value = 1}, pci);
    REQUIRE(pci.writes.size() == 1);
    CHECK(pci.writes[0].first == 0x64);
    CHECK(pci.memory_writes.empty());
    CHECK(pci.fallbacks == 0);

    FakePorts wide;  // an I/O address past 16 bits is not a port
    reboot(ResetRegister{.space = kSystemIo, .address = 0x1'0000, .value = 1}, wide);
    REQUIRE(wide.writes.size() == 1);
    CHECK(wide.writes[0].first == 0x64);
}

TEST_CASE("the keyboard controller is not written while its input buffer stays full") {
    FakePorts busy;
    busy.controller_status = 2;
    reboot(std::nullopt, busy);
    CHECK(busy.writes.empty());
}

TEST_CASE("a memory-space reset register is written through a mapping, then the keyboard controller") {
    FakePorts ports;
    reboot(ResetRegister{.space = kSystemMemory, .address = 0xFED0'0F00, .value = 0x0E}, ports);
    REQUIRE(ports.memory_writes.size() == 1);
    CHECK(ports.memory_writes[0] == std::pair<std::uint64_t, std::uint8_t>{0xFED0'0F00, 0x0E});
    CHECK(ports.fallbacks == 1);
    REQUIRE(ports.writes.size() == 1);
    CHECK(ports.writes[0] == std::pair<std::uint16_t, std::uint8_t>{0x64, 0xFE});

    FakePorts unmappable;  // a page that cannot be mapped is not written: straight to the controller
    unmappable.mappable = false;
    reboot(ResetRegister{.space = kSystemMemory, .address = 0xFED0'0F00, .value = 0x0E}, unmappable);
    CHECK(unmappable.memory_writes.empty());
    CHECK(unmappable.fallbacks == 0);
    REQUIRE(unmappable.writes.size() == 1);
    CHECK(unmappable.writes[0].first == 0x64);
}

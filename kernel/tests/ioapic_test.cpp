#include "aios/kernel/arch/x86_64/ioapic.hpp"

#include <array>
#include <cstdint>

#include <doctest/doctest.h>

using namespace aios::kernel::arch::ioapic;
using aios::kernel::acpi::InterruptOverride;
using aios::kernel::acpi::IoApic;
using aios::kernel::acpi::Madt;

namespace {

Madt q35() {
    Madt m;
    m.io_apics[0] = IoApic{.id = 0, .address = 0xFEC00000, .gsi_base = 0};
    m.io_apic_count = 1;
    // QEMU q35: IRQ 0 -> GSI 2, and IRQs 5, 9, 10, 11 level-triggered, active high.
    m.overrides[0] = InterruptOverride{.source = 0, .gsi = 2, .flags = 0};
    m.overrides[1] = InterruptOverride{.source = 9, .gsi = 9, .flags = 0x000D};
    m.override_count = 2;
    return m;
}

// I/O APIC registers behind IOREGSEL/IOWIN, with 24 redirection entries.
struct FakeIoApic {
    std::array<std::uint32_t, 0x100> regs{};  // every 8-bit register index
    std::uint8_t selected = 0;
    std::array<std::uint8_t, 8> order{};
    int writes = 0;
    FakeIoApic() { regs[1] = 0x00170020; }  // version 0x20, max redirection entry 23
    void select(std::uint8_t reg) { selected = reg; }
    std::uint32_t read() const { return regs[selected]; }
    void write(std::uint32_t v) {
        if (writes < 8) {
            order[static_cast<std::size_t>(writes)] = selected;
        }
        ++writes;
        regs[selected] = v;
    }
};

}  // namespace

TEST_CASE("an ISA IRQ without an override keeps its number, edge-triggered and active high") {
    const auto r = isa_route(q35(), 1);
    CHECK(r.gsi == 1);
    CHECK_FALSE(r.active_low);
    CHECK_FALSE(r.level);
}

TEST_CASE("an interrupt source override moves the IRQ and sets its polarity and trigger") {
    CHECK(isa_route(q35(), 0).gsi == 2);
    const auto sci = isa_route(q35(), 9);
    CHECK(sci.gsi == 9);
    CHECK(sci.level);
    CHECK_FALSE(sci.active_low);
    Madt m = q35();
    m.overrides[2] = InterruptOverride{.source = 12, .gsi = 20, .flags = 0x000F};
    m.override_count = 3;
    const auto low = isa_route(m, 12);
    CHECK(low.gsi == 20);
    CHECK(low.active_low);
    CHECK(low.level);
}

TEST_CASE("the I/O APIC serving a GSI is the one whose range starts closest below it") {
    Madt m = q35();
    m.io_apics[1] = IoApic{.id = 1, .address = 0xFEC01000, .gsi_base = 24};
    m.io_apic_count = 2;
    const auto first = io_apic_for(m, 1);
    REQUIRE(first.has_value());
    CHECK(first->index == 0);
    CHECK(first->pin == 1);
    const auto second = io_apic_for(m, 30);
    REQUIRE(second.has_value());
    CHECK(second->index == 1);
    CHECK(second->pin == 6);
    Madt none;
    CHECK_FALSE(io_apic_for(none, 1).has_value());
}

TEST_CASE("a redirection entry carries vector, polarity, trigger, mask and destination") {
    const std::uint64_t plain = redirection_entry(0x31, 0, Route{.gsi = 1}, true);
    CHECK(plain == ((std::uint64_t{1} << 16) | 0x31));
    const std::uint64_t level_low =
        redirection_entry(0x45, 3, Route{.gsi = 20, .active_low = true, .level = true}, false);
    CHECK(level_low == ((std::uint64_t{3} << 56) | (1U << 15) | (1U << 13) | 0x45));
}

TEST_CASE("programming a pin writes the high word first and refuses pins past the last entry") {
    FakeIoApic io;
    CHECK(program(io, 1, 0x0300'0000'0001'0031ULL));
    CHECK(io.regs[0x12] == 0x00010031U);
    CHECK(io.regs[0x13] == 0x03000000U);
    CHECK(io.order[0] == 0x13);  // the destination is set before the low word can unmask
    CHECK(io.order[1] == 0x12);
    CHECK(max_pin(io) == 23);
    CHECK_FALSE(program(io, 24, 0));
    CHECK(io.writes == 2);
    // Register indexes are 8 bits: entries from 120 on cannot be addressed.
    io.regs[1] = 0x00FF0020;
    CHECK_FALSE(program(io, 120, 0));
    CHECK(io.writes == 2);
}

#include "aios/kernel/pci/msix.hpp"

#include <array>
#include <cstdint>

#include <doctest/doctest.h>

using namespace aios::kernel::pci;

namespace {

struct Config {
    std::array<std::uint8_t, 256> bytes{};
    void set16(std::size_t at, std::uint16_t v) {
        bytes[at] = static_cast<std::uint8_t>(v);
        bytes[at + 1] = static_cast<std::uint8_t>(v >> 8);
    }
    void set32(std::size_t at, std::uint32_t v) {
        set16(at, static_cast<std::uint16_t>(v));
        set16(at + 2, static_cast<std::uint16_t>(v >> 16));
    }
    auto reader() const {
        return [this](std::size_t at) { return bytes[at]; };
    }
};

Config with_msix() {
    Config c;
    c.bytes[0x06] = 0x10;  // capability list present
    c.bytes[0x34] = 0x40;
    c.bytes[0x40] = 0x09;  // a vendor capability first
    c.bytes[0x41] = 0x50;
    c.bytes[0x50] = 0x11;  // MSI-X
    c.bytes[0x51] = 0x00;
    c.set16(0x52, 0x0002);      // table size 3 (N - 1 encoded)
    c.set32(0x54, 0x00002001);  // table in BAR 1 at 0x2000
    c.set32(0x58, 0x00003001);  // PBA in BAR 1 at 0x3000
    return c;
}

}  // namespace

TEST_CASE("the MSI-X capability gives the table's BAR, offset and size") {
    const Config c = with_msix();
    const MsixInfo m = find_msix(c.reader()).value();
    CHECK(m.cap_offset == 0x50);
    CHECK(m.table_bar == 1);
    CHECK(m.table_offset == 0x2000);
    CHECK(m.table_size == 3);
}

TEST_CASE("devices without MSI-X, or with a looping capability list, are reported") {
    Config none;
    none.bytes[0x06] = 0x10;
    none.bytes[0x34] = 0x40;
    none.bytes[0x40] = 0x05;  // MSI only
    CHECK(find_msix(none.reader()).error() == MsixError::NotFound);
    Config loop = none;
    loop.bytes[0x41] = 0x40;
    CHECK(find_msix(loop.reader()).error() == MsixError::Malformed);
}

TEST_CASE("an MSI-X table entry targets one local APIC with one vector, unmasked") {
    const MsixEntry e = msix_entry(/*apic_id=*/3, /*vector=*/0x41);
    CHECK(e.address_low == 0xFEE03000U);
    CHECK(e.address_high == 0U);
    CHECK(e.data == 0x41U);
    CHECK(e.control == 0U);
}

TEST_CASE("enabling MSI-X sets Enable and clears Function Mask in the message control word") {
    CHECK(msix_control_enabled(0x0002) == 0x8002);
    CHECK(msix_control_enabled(0x4002) == 0x8002);
}

TEST_CASE("the MSI-X table's entry 0 must sit in one page that the driver does not get") {
    // Driver pages: 0xF0000000 .. 0xF0001FFF (two pages from a BAR at 0xF0000000).
    constexpr std::uint64_t kDriverBase = 0xF0000000;
    CHECK(msix_entry0_placement_ok(0xF0002000, kDriverBase, 2));
    CHECK(msix_entry0_placement_ok(0xE0000000, kDriverBase, 2));
    // Another BAR sharing the driver's page (BAR1 at 0xF0000800), and the last driver page.
    CHECK_FALSE(msix_entry0_placement_ok(0xF0000800, kDriverBase, 1));
    CHECK_FALSE(msix_entry0_placement_ok(0xF0001000, kDriverBase, 2));
    // An unaligned driver BAR still hands out whole pages.
    CHECK_FALSE(msix_entry0_placement_ok(0xF0000010, 0xF0000800, 1));
    // Entry 0 (16 bytes) crossing into the next page.
    CHECK_FALSE(msix_entry0_placement_ok(0xF0003FF8, kDriverBase, 2));
    CHECK(msix_entry0_placement_ok(0xF0003FF0, kDriverBase, 2));
}

#include "aios/kernel/time/rtc.hpp"

#include <array>
#include <cstdint>

#include <doctest/doctest.h>

using namespace aios::kernel::time;

namespace {

// CMOS registers behind index port 0x70 and data port 0x71. `updating` reads of register 0x0A
// report an update in progress before the clock settles; `tick_after` reads change the seconds.
struct FakeCmos {
    std::array<std::uint8_t, 128> reg{};
    std::uint8_t index = 0;
    int updating = 0;
    int tick_after = -1;
    int reads = 0;
    bool nmi_masked = false;
    void outb(std::uint16_t port, std::uint8_t v) {
        if (port == 0x70) {
            index = v & 0x7F;
            nmi_masked = (v & 0x80) != 0;  // bit 7 of the index port masks NMIs until rewritten
        }
    }
    std::uint8_t inb(std::uint16_t port) {
        if (port != 0x71) {
            return 0xFF;
        }
        if (index == 0x0A) {
            return updating-- > 0 ? 0x80 : 0x00;
        }
        if (tick_after >= 0 && reads++ == tick_after) {
            reg[0x00] = 0x59;  // the clock ticked between two reads
        }
        return reg[index];
    }
    void pause() {}
};

FakeCmos bcd_clock() {
    FakeCmos c;
    c.reg[0x00] = 0x56;  // seconds, BCD
    c.reg[0x02] = 0x34;
    c.reg[0x04] = 0x12;
    c.reg[0x07] = 0x29;
    c.reg[0x08] = 0x12;
    c.reg[0x09] = 0x26;
    c.reg[0x0B] = 0x02;  // 24-hour, BCD
    return c;
}

}  // namespace

TEST_CASE("a BCD, 24-hour RTC reads as a date and time") {
    auto c = bcd_clock();
    const DateTime t = read_rtc(c).value();
    CHECK(t.year == 2026);
    CHECK(t.month == 12);
    CHECK(t.day == 29);
    CHECK(t.hour == 12);
    CHECK(t.minute == 34);
    CHECK(t.second == 56);
}

TEST_CASE("binary mode and 12-hour mode are decoded") {
    RtcRegisters r{.second = 5, .minute = 4, .hour = 0x80 | 12, .day = 1, .month = 1, .year = 27, .status_b = 0x04};
    const DateTime noon_pm = decode_rtc(r).value();  // binary, 12-hour: 12 PM is noon
    CHECK(noon_pm.hour == 12);
    CHECK(noon_pm.year == 2027);
    r.hour = 12;  // 12 AM is midnight
    CHECK(decode_rtc(r).value().hour == 0);
    r.hour = 0x80 | 3;  // 3 PM
    CHECK(decode_rtc(r).value().hour == 15);
    RtcRegisters bcd12{.second = 0, .minute = 0, .hour = 0x80 | 0x11, .day = 1, .month = 1, .year = 0, .status_b = 0};
    CHECK(decode_rtc(bcd12).value().hour == 23);  // 11 PM in BCD
}

TEST_CASE("out-of-range or non-BCD fields are refused") {
    RtcRegisters bad{.second = 0x60, .minute = 0, .hour = 0, .day = 1, .month = 1, .year = 0, .status_b = 0x02};
    CHECK(decode_rtc(bad).error() == RtcError::BadValue);  // 60 seconds
    bad.second = 0x1A;                                     // not BCD
    CHECK(decode_rtc(bad).error() == RtcError::BadValue);
    RtcRegisters feb{.second = 0, .minute = 0, .hour = 0, .day = 0x30, .month = 2, .year = 0x26, .status_b = 0x02};
    CHECK(decode_rtc(feb).error() == RtcError::BadValue);  // 30 February
    feb.day = 0x29;
    CHECK(decode_rtc(feb).error() == RtcError::BadValue);  // 2026 is not a leap year
    feb.year = 0x28;
    CHECK(decode_rtc(feb).value().day == 29);
}

TEST_CASE("the RTC is read only outside an update, and twice until two reads agree") {
    auto c = bcd_clock();
    c.updating = 3;
    CHECK(read_rtc(c).value().second == 56);
    auto ticking = bcd_clock();
    ticking.tick_after = 2;  // the first read sees 56, the next ones 59
    CHECK(read_rtc(ticking).value().second == 59);
    auto stuck = bcd_clock();
    stuck.updating = 1'000'000'000;  // never settles
    CHECK(read_rtc(stuck).error() == RtcError::Busy);
}

TEST_CASE("a date and time convert to Unix seconds") {
    CHECK(unix_seconds(DateTime{.year = 1970, .month = 1, .day = 1}) == 0);
    CHECK(unix_seconds(DateTime{.year = 2000, .month = 3, .day = 1}) == 951'868'800);
    CHECK(unix_seconds(DateTime{.year = 2026, .month = 12, .day = 29, .hour = 12, .minute = 34, .second = 56}) ==
          1'798'547'696);
}

TEST_CASE("reading the RTC leaves NMIs unmasked, on success and on failure") {
    auto ok = bcd_clock();
    REQUIRE(read_rtc(ok).has_value());
    CHECK_FALSE(ok.nmi_masked);
    auto stuck = bcd_clock();
    stuck.updating = 1'000'000'000;
    REQUIRE_FALSE(read_rtc(stuck).has_value());
    CHECK_FALSE(stuck.nmi_masked);
    auto bad = bcd_clock();
    bad.reg[0x08] = 0x13;  // month 13
    REQUIRE_FALSE(read_rtc(bad).has_value());
    CHECK_FALSE(bad.nmi_masked);
}

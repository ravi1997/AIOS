#include "aios/kernel/time/timeouts.hpp"

#include <cstdint>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

using aios::kernel::time::ticks_for_ms;
using aios::kernel::time::Timeouts;

namespace {

using Fired = std::vector<std::pair<std::uint32_t, std::uint64_t>>;

Fired expire(Timeouts<4>& t, std::uint64_t now) {
    Fired fired;
    t.expire(now, [&](std::uint32_t endpoint, std::uint64_t bits) { fired.emplace_back(endpoint, bits); });
    return fired;
}

}  // namespace

TEST_CASE("a timeout notifies its endpoint once, at its deadline and not before") {
    Timeouts<4> t;
    CHECK_FALSE(t.any_armed());
    REQUIRE(t.arm(1, 17, 0x2, 100));
    CHECK(t.any_armed());
    CHECK(expire(t, 99).empty());
    CHECK(expire(t, 100) == Fired{{17, 0x2}});
    CHECK_FALSE(t.any_armed());
    CHECK(expire(t, 1000).empty());
}

TEST_CASE("arming again replaces a slot's timeout, and cancel drops it") {
    Timeouts<4> t;
    REQUIRE(t.arm(0, 3, 0x1, 50));
    REQUIRE(t.arm(0, 4, 0x8, 80));
    CHECK(expire(t, 60).empty());
    CHECK(expire(t, 80) == Fired{{4, 0x8}});
    REQUIRE(t.arm(2, 5, 0x4, 90));
    t.cancel(2);
    CHECK_FALSE(t.any_armed());
    CHECK(expire(t, 100).empty());
}

TEST_CASE("slots expire independently, in slot order when due together") {
    Timeouts<4> t;
    REQUIRE(t.arm(3, 9, 0x1, 10));
    REQUIRE(t.arm(1, 8, 0x2, 10));
    REQUIRE(t.arm(2, 7, 0x4, 20));
    CHECK(expire(t, 15) == Fired{{8, 0x2}, {9, 0x1}});
    CHECK(t.any_armed());
    CHECK(expire(t, 20) == Fired{{7, 0x4}});
}

TEST_CASE("arm refuses a slot out of range and empty bits") {
    Timeouts<4> t;
    CHECK_FALSE(t.arm(4, 1, 0x1, 10));
    CHECK_FALSE(t.arm(0, 1, 0, 10));
    CHECK_FALSE(t.any_armed());
    t.cancel(7);  // out of range: nothing to do
}

TEST_CASE("a callback may arm the slot that just fired again") {
    Timeouts<4> t;
    REQUIRE(t.arm(0, 1, 0x1, 5));
    int calls = 0;
    t.expire(5, [&](std::uint32_t, std::uint64_t) {
        ++calls;
        // The callback runs without the table's lock held, so it can re-arm (a periodic timer).
        CHECK(t.arm(0, 1, 0x1, 10));
    });
    CHECK(calls == 1);
    CHECK(t.any_armed());
}

TEST_CASE("milliseconds round up to whole ticks plus one, so a timeout never fires early") {
    // The tick in progress when the timeout is armed has partly passed: one more covers it.
    CHECK(ticks_for_ms(0, 1000) == 1);
    CHECK(ticks_for_ms(1, 1000) == 2);
    CHECK(ticks_for_ms(5, 1000) == 6);
    CHECK(ticks_for_ms(1, 100) == 2);                     // 0.1 tick rounds up to 1
    CHECK(ticks_for_ms(25, 100) == 4);                    // 2.5 ticks -> 3, + 1
    CHECK(ticks_for_ms(UINT64_MAX, 1000) == UINT64_MAX);  // saturates instead of wrapping
}

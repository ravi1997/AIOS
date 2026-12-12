#include "aios/kernel/time/timer_math.hpp"

#include <cstdint>

#include <doctest/doctest.h>

using aios::kernel::time::timer_initial_count;

TEST_CASE("timer_initial_count scales a calibration window to one tick") {
    // 62500 counts in 10 ms is 6.25 MHz, so a 1000 Hz tick is 6250 counts.
    CHECK(timer_initial_count(62500, 10, 1000) == 6250);
    CHECK(timer_initial_count(62500, 10, 100) == 62500);
}

TEST_CASE("timer_initial_count refuses a zero rate or window and never returns zero") {
    CHECK(timer_initial_count(62500, 10, 0) == 0);
    CHECK(timer_initial_count(62500, 0, 1000) == 0);
    CHECK(timer_initial_count(5, 10, 1000) == 1);                // too slow a clock still ticks
    CHECK(timer_initial_count(0xFFFFFFFF, 1, 1) == 0xFFFFFFFF);  // clamped to the 32-bit register
}

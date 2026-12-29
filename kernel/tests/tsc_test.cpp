#include "aios/kernel/time/tsc.hpp"

#include <cstdint>

#include <doctest/doctest.h>

using namespace aios::kernel::time;

namespace {

// PIT channel 2 behind ports 0x42/0x43/0x61 and a TSC that advances `per_poll` cycles every time
// port 0x61 is read. OUT2 (port 0x61 bit 5) rises `polls` reads after the gate goes high.
struct FakePit {
    std::uint64_t tsc = 1'000;
    std::uint64_t per_poll = 0;
    int polls = 0;
    int left = 0;
    bool gate = false;
    std::uint16_t count = 0;
    int count_bytes = 0;
    std::uint8_t mode = 0;
    int runs = 0;
    std::uint64_t gate_delay = 0;  // cycles lost while raising the gate (a descheduled vCPU, an SMI)
    int delayed_runs = 0;          // how many runs, from the first, lose them
    std::uint8_t inb(std::uint16_t port) {
        if (port != 0x61) {
            return 0;
        }
        if (gate) {
            tsc += per_poll;
            if (left > 0) {
                --left;
            }
        }
        return static_cast<std::uint8_t>((gate ? 0x01 : 0x00) | (gate && left == 0 ? 0x20 : 0x00));
    }
    void outb(std::uint16_t port, std::uint8_t v) {
        if (port == 0x43) {
            mode = v;
            count_bytes = 0;
        } else if (port == 0x42) {
            count = count_bytes++ == 0 ? v : static_cast<std::uint16_t>(count | (v << 8));
        } else if (port == 0x61) {
            const bool rising = !gate && (v & 0x01) != 0;
            gate = (v & 0x01) != 0;
            if (rising) {
                left = polls;
                ++runs;
                if (runs <= delayed_runs) {
                    tsc += gate_delay;
                }
            }
        }
    }
    std::uint64_t rdtsc() { return tsc; }
    void pause() {}
};

}  // namespace

TEST_CASE("CPUID 0x80000007 EDX bit 8 says the TSC is invariant") {
    CHECK(invariant_tsc(1U << 8));
    CHECK_FALSE(invariant_tsc(0));
    CHECK_FALSE(invariant_tsc(~(1U << 8)));
}

TEST_CASE("the TSC is calibrated against a 10 ms PIT channel 2 countdown") {
    FakePit pit;
    pit.per_poll = 10'000;
    pit.polls = 3'000;  // 30 million cycles over 11931 PIT ticks: 3.0002 GHz
    const std::uint64_t hz = calibrate_tsc(pit).value();
    const std::uint64_t truth = 30'000'000ULL * 1'193'182ULL / 11'931ULL;
    CHECK(hz > truth - truth / 1000);
    CHECK(hz < truth + truth / 1000);
    CHECK(pit.mode == 0xB0);     // channel 2, lo/hi byte, mode 0
    CHECK(pit.count == 11'931);  // 1.193182 MHz for 10 ms
    CHECK(pit.runs == 3);
}

TEST_CASE("a window whose start was delayed is rejected, not taken as a short one") {
    // 9 ms of a 3 GHz TSC lost between raising the gate and reading the counter would leave a
    // window of 1 ms: about 300 MHz if it were trusted.
    FakePit pit;
    pit.per_poll = 10'000;
    pit.polls = 3'000;
    pit.gate_delay = 27'000'000;
    pit.delayed_runs = 2;
    const std::uint64_t hz = calibrate_tsc(pit).value();
    const std::uint64_t truth = 30'000'000ULL * 1'193'182ULL / 11'931ULL;
    CHECK(hz > truth - truth / 1000);
    CHECK(hz < truth + truth / 1000);
    CHECK(pit.runs == 5);  // two rejected, then three good windows
}

TEST_CASE("a TSC that never gives a tight window is unstable, not a frequency") {
    FakePit pit;
    pit.per_poll = 10'000;
    pit.polls = 3'000;
    pit.gate_delay = 1'000'000;
    pit.delayed_runs = 1'000;
    CHECK(calibrate_tsc(pit).error() == TscError::Unstable);
}

TEST_CASE("polls too coarse to bound the end of the window are rejected") {
    FakePit pit;
    pit.per_poll = 1'000'000;  // each poll costs 1/30 of the window
    pit.polls = 30;
    CHECK(calibrate_tsc(pit).error() == TscError::Unstable);
}

TEST_CASE("a PIT whose output never rises is a timeout, not a frequency") {
    FakePit stuck;
    stuck.per_poll = 1;
    stuck.polls = 1'000'000'000;
    CHECK(calibrate_tsc(stuck).error() == TscError::Timeout);
}

TEST_CASE("TSC cycles convert to nanoseconds without overflow") {
    CHECK(tsc_to_ns(3'000'000'000ULL, 3'000'000'000ULL) == 1'000'000'000ULL);
    CHECK(tsc_to_ns(3, 3'000'000'000ULL) == 1);
    // A year of cycles at 5 GHz: the product overflows 64 bits, the result does not.
    const std::uint64_t year = 5'000'000'000ULL * 31'536'000ULL;
    CHECK(tsc_to_ns(year, 5'000'000'000ULL) == 31'536'000ULL * 1'000'000'000ULL);
    CHECK(tsc_to_ns(123, 0) == 0);
}

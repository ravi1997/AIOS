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
    pit.polls = 3'000;  // 30 million cycles in 10 ms: 3 GHz
    const std::uint64_t hz = calibrate_tsc(pit).value();
    CHECK(hz == 3'000'000'000ULL);
    CHECK(pit.mode == 0xB0);     // channel 2, lo/hi byte, mode 0
    CHECK(pit.count == 11'931);  // 1.193182 MHz for 10 ms
    CHECK(pit.runs == 3);        // the shortest of three windows is kept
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

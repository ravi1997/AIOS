#include "aios/kernel/time/clock.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include <doctest/doctest.h>

using namespace aios::kernel::time;
using aios::kernel::sys::ClockReading;

namespace {

constexpr std::uint64_t kHz = 2'000'000'000;
constexpr std::uint64_t kOrigin = 5'000;
constexpr std::int64_t kBootUnix = 1'798'502'400;  // 2026-12-29 00:00:00 UTC
constexpr std::uint64_t kNs = 1'000'000'000;

}  // namespace

TEST_CASE("a clock that was never started gives no reading") {
    MonotonicClock clock;
    CHECK_FALSE(clock.started());
    CHECK_FALSE(clock.read(kOrigin).has_value());
}

TEST_CASE("an unknown TSC frequency cannot start the clock") {
    MonotonicClock clock;
    CHECK_FALSE(clock.start(kOrigin, 0, kBootUnix));
    CHECK_FALSE(clock.started());
}

TEST_CASE("the clock counts nanoseconds since it started and adds the RTC's wall time") {
    MonotonicClock clock;
    REQUIRE(clock.start(kOrigin, kHz, kBootUnix));
    const auto zero = clock.read(kOrigin);
    REQUIRE(zero.has_value());
    CHECK(zero->monotonic_ns == 0);
    CHECK(zero->unix_ns == static_cast<std::uint64_t>(kBootUnix) * kNs);
    const auto later = clock.read(kOrigin + kHz + kHz / 2);
    REQUIRE(later.has_value());
    CHECK(later->monotonic_ns == 1'500'000'000);
    CHECK(later->unix_ns == static_cast<std::uint64_t>(kBootUnix) * kNs + 1'500'000'000);
}

TEST_CASE("without a wall clock the reading's Unix time is zero") {
    MonotonicClock clock;
    REQUIRE(clock.start(kOrigin, kHz, std::nullopt));
    const auto r = clock.read(kOrigin + kHz);
    REQUIRE(r.has_value());
    CHECK(r->monotonic_ns == kNs);
    CHECK(r->unix_ns == 0);
}

TEST_CASE("a wall time before 1970 is treated as unknown") {
    MonotonicClock clock;
    REQUIRE(clock.start(kOrigin, kHz, -1));
    CHECK(clock.read(kOrigin)->unix_ns == 0);
}

TEST_CASE("readings never go backwards, even when another CPU's TSC is behind") {
    MonotonicClock clock;
    REQUIRE(clock.start(kOrigin, kHz, kBootUnix));
    const auto ahead = clock.read(kOrigin + 3 * kHz);
    REQUIRE(ahead.has_value());
    // A counter behind the last reading, then one behind the origin itself.
    const auto behind = clock.read(kOrigin + kHz);
    const auto before_origin = clock.read(kOrigin - 1'000);
    REQUIRE(behind.has_value());
    REQUIRE(before_origin.has_value());
    CHECK(behind->monotonic_ns == ahead->monotonic_ns);
    CHECK(before_origin->monotonic_ns == ahead->monotonic_ns);
    CHECK(behind->unix_ns == ahead->unix_ns);
    const auto onward = clock.read(kOrigin + 4 * kHz);
    CHECK(onward->monotonic_ns == 4 * kNs);
}

TEST_CASE("the clock starts only once") {
    MonotonicClock clock;
    REQUIRE(clock.start(kOrigin, kHz, kBootUnix));
    CHECK_FALSE(clock.start(kOrigin + kHz, kHz / 2, 0));
    CHECK(clock.read(kOrigin + kHz)->monotonic_ns == kNs);
}

TEST_CASE("readers on several threads never see the clock go backwards") {
    MonotonicClock clock;
    REQUIRE(clock.start(kOrigin, kHz, kBootUnix));
    constexpr int kThreads = 4;
    constexpr std::uint64_t kReads = 20'000;
    std::array<bool, kThreads> monotonic{};
    std::array<std::uint64_t, kThreads> highest{};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            // Each thread's counter runs at its own offset, as unsynchronised TSCs would.
            const auto skew = static_cast<std::uint64_t>(t) * 7'919;
            std::uint64_t last = 0;
            bool ok = true;
            for (std::uint64_t i = 0; i < kReads; ++i) {
                const std::uint64_t ns = clock.read(kOrigin + i * 1'000 + skew)->monotonic_ns;
                ok = ok && ns >= last;
                last = ns;
            }
            monotonic[static_cast<std::size_t>(t)] = ok;
            highest[static_cast<std::size_t>(t)] = last;
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    std::uint64_t top = 0;
    for (int t = 0; t < kThreads; ++t) {
        CHECK(monotonic[static_cast<std::size_t>(t)]);
        top = std::max(top, highest[static_cast<std::size_t>(t)]);
    }
    const std::uint64_t largest = tsc_to_ns((kReads - 1) * 1'000 + (kThreads - 1) * 7'919, kHz);
    CHECK(top == largest);
    CHECK(clock.read(kOrigin)->monotonic_ns == largest);
}

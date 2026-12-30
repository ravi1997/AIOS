// Reads the kernel's clock (roadmap M14.2c). The kernel says what it should find in the second
// argument: all ones when there is no clock (every read is NoClock), 0 for a clock without wall
// time (unix_ns stays 0), else the RTC's Unix seconds when the clock started (unix_ns starts there
// and is within an hour of it). With a clock, a bad pointer is refused and two readings a busy loop
// apart move forward together. Exits with 0 when all of that holds, else the failed check's number.

#include <cstdint>

#include "aios/user/sys.hpp"

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t expect) noexcept {
    using aios::user::SysError;
    aios::kernel::sys::ClockReading first{};
    aios::kernel::sys::ClockReading second{};
    if (expect == ~std::uint64_t{0}) {
        if (aios::user::clock(first) != SysError::NoClock) {
            return 7;
        }
        constexpr char kNone[] = "AIOS user: the kernel has no clock and says so\n";
        return aios::user::print(console, kNone) == SysError::Ok ? 0 : 6;
    }
    if (aios::user::syscall(aios::user::Number::Clock, 0) != static_cast<std::uint64_t>(SysError::BadUserPointer)) {
        return 1;
    }
    if (aios::user::clock(first) != SysError::Ok) {
        return 2;
    }
    for (int i = 0; i < 100'000; ++i) {
        asm volatile("pause");
    }
    if (aios::user::clock(second) != SysError::Ok) {
        return 3;
    }
    if (second.monotonic_ns <= first.monotonic_ns || first.monotonic_ns == 0) {
        return 4;
    }
    constexpr std::uint64_t kNs = 1'000'000'000;
    if (expect == 0) {
        if (first.unix_ns != 0 || second.unix_ns != 0) {
            return 5;
        }
        constexpr char kNoWall[] = "AIOS user: the clock moves forward and has no wall time\n";
        return aios::user::print(console, kNoWall) == SysError::Ok ? 0 : 6;
    }
    if (first.unix_ns < expect * kNs || first.unix_ns > (expect + 3600) * kNs ||
        second.unix_ns - first.unix_ns != second.monotonic_ns - first.monotonic_ns) {
        return 5;
    }
    constexpr char kDone[] = "AIOS user: the clock moves forward and knows the date\n";
    return aios::user::print(console, kDone) == SysError::Ok ? 0 : 6;
}

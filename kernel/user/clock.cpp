// Reads the kernel's clock (roadmap M14.2c): a bad pointer is refused, two readings a busy loop
// apart move forward, and the wall time is after 2020. Exits with 0 when all of that holds, or with
// the number of the first check that failed.

#include <cstdint>

#include "aios/user/sys.hpp"

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t /*unused*/) noexcept {
    using aios::user::SysError;
    if (aios::user::syscall(aios::user::Number::Clock, 0) != static_cast<std::uint64_t>(SysError::BadUserPointer)) {
        return 1;
    }
    aios::kernel::sys::ClockReading first{};
    aios::kernel::sys::ClockReading second{};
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
    constexpr std::uint64_t k2020 = 1'577'836'800ULL * 1'000'000'000ULL;
    if (first.unix_ns < k2020 || second.unix_ns - first.unix_ns != second.monotonic_ns - first.monotonic_ns) {
        return 5;
    }
    constexpr char kDone[] = "AIOS user: the clock moves forward and knows the date\n";
    return aios::user::print(console, kDone) == SysError::Ok ? 0 : 6;
}

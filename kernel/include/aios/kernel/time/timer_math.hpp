#pragma once

// Tick arithmetic for the local APIC timer, kept free of hardware so it can be tested hosted.

#include <algorithm>
#include <cstdint>

namespace aios::kernel::time {

/// Initial count for a periodic timer that ticks `hz` times a second, given that it counted
/// `counts_per_window` in a calibration window of `window_ms` milliseconds. Returns 0 (no timer) for
/// a zero rate or window, otherwise at least 1 and at most the 32-bit register's maximum.
constexpr std::uint32_t timer_initial_count(std::uint32_t counts_per_window, std::uint32_t window_ms,
                                            std::uint32_t hz) noexcept {
    if (hz == 0 || window_ms == 0) {
        return 0;
    }
    const std::uint64_t per_tick = std::uint64_t{counts_per_window} * 1000 / window_ms / hz;
    return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(per_tick, 1, UINT32_MAX));
}

}  // namespace aios::kernel::time

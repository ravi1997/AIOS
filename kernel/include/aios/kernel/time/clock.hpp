#pragma once

// The clock that user domains read through the Clock system call (roadmap M14.2c): nanoseconds
// since the kernel started it, counted on the TSC, plus the wall time the RTC gave at that moment.
// Hardware-free (the caller passes the TSC value), so it is tested hosted.

#include <atomic>
#include <cstdint>
#include <optional>

#include "aios/kernel/syscall.hpp"
#include "aios/kernel/time/tsc.hpp"

namespace aios::kernel::time {

class MonotonicClock {
public:
    /// Starts the clock at TSC value `tsc` ticking at `hz`, with `unix_seconds` the RTC's wall time
    /// at that moment (nullopt, or a time before 1970, when there is none). False when `hz` is 0 or
    /// the clock already runs. Call before any CPU reads it.
    bool start(std::uint64_t tsc, std::uint64_t hz, std::optional<std::int64_t> unix_seconds) noexcept {
        if (hz == 0 || started()) {
            return false;
        }
        constexpr std::int64_t kNsPerSecond = 1'000'000'000;
        origin_ = tsc;
        hz_ = hz;
        unix_ns_at_origin_ = unix_seconds && *unix_seconds >= 0
                                 ? static_cast<std::uint64_t>(*unix_seconds) * static_cast<std::uint64_t>(kNsPerSecond)
                                 : 0;
        started_.store(true, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool started() const noexcept { return started_.load(std::memory_order_acquire); }

    /// The reading for TSC value `tsc`, or nullopt before start(). Readings never decrease, even
    /// when CPUs' counters disagree or are not invariant: a value behind the latest reading any CPU
    /// got returns that reading instead. unix_ns is 0 when the wall time is unknown.
    /// TODO(roadmap M14.2): resynchronise with the RTC when the TSC is not invariant, and decide
    /// whether reading the clock should need a capability (it is a timing source).
    [[nodiscard]] std::optional<sys::ClockReading> read(std::uint64_t tsc) noexcept {
        if (!started()) {
            return std::nullopt;
        }
        const std::uint64_t ns = tsc_to_ns(tsc >= origin_ ? tsc - origin_ : 0, hz_);
        std::uint64_t last = latest_.load(std::memory_order_relaxed);
        while (ns > last && !latest_.compare_exchange_weak(last, ns, std::memory_order_relaxed)) {
        }
        const std::uint64_t now = ns > last ? ns : last;
        return sys::ClockReading{.monotonic_ns = now,
                                 .unix_ns = unix_ns_at_origin_ == 0 ? 0 : unix_ns_at_origin_ + now};
    }

private:
    std::uint64_t origin_ = 0;
    std::uint64_t hz_ = 0;
    std::uint64_t unix_ns_at_origin_ = 0;
    std::atomic<std::uint64_t> latest_{0};
    std::atomic<bool> started_{false};
};

}  // namespace aios::kernel::time

#pragma once

// The time-stamp counter: whether it is invariant, its frequency measured against PIT channel 2,
// and cycle-to-nanosecond conversion. Hardware-free behind a Ports type (inb, outb, rdtsc, pause),
// so it is tested hosted.

#include <algorithm>
#include <cstdint>
#include <expected>

namespace aios::kernel::time {

enum class TscError : std::uint8_t {
    Timeout,  // PIT channel 2's output never rose
};

/// Whether CPUID leaf 0x80000007's EDX says the TSC is invariant (bit 8): it ticks at a constant
/// rate in every P-, C- and T-state, so it can serve as a clock.
constexpr bool invariant_tsc(std::uint32_t edx_80000007) noexcept {
    return (edx_80000007 & (1U << 8)) != 0;
}

/// Nanoseconds in `cycles` TSC cycles at `hz`, without overflowing the intermediate product.
/// Zero when the frequency is unknown.
constexpr std::uint64_t tsc_to_ns(std::uint64_t cycles, std::uint64_t hz) noexcept {
    if (hz == 0) {
        return 0;
    }
    constexpr std::uint64_t kNsPerSecond = 1'000'000'000;
    return cycles / hz * kNsPerSecond + cycles % hz * kNsPerSecond / hz;
}

/// The TSC frequency in Hz, measured over three 10 ms countdowns of PIT channel 2 (gated through
/// port 0x61, mode 0, 1.193182 MHz); the shortest window is kept, since anything that delays the
/// reads only lengthens one. Run with interrupts off. Timeout when the PIT output never rises.
template <class Ports>
std::expected<std::uint64_t, TscError> calibrate_tsc(Ports& ports) {
    constexpr std::uint16_t kGate = 0x61;
    constexpr std::uint32_t kPitHz = 1'193'182;
    constexpr std::uint32_t kWindowMs = 10;
    constexpr auto kCount = static_cast<std::uint16_t>(kPitHz * kWindowMs / 1000);
    std::uint64_t best = UINT64_MAX;
    for (int run = 0; run < 3; ++run) {
        // Channel 2 holds while its gate is low: program it gated off, then raise the gate and
        // read the TSC together.
        const auto gate_off = static_cast<std::uint8_t>(ports.inb(kGate) & 0xFCU);  // speaker off
        ports.outb(kGate, gate_off);
        ports.outb(0x43, 0xB0);  // channel 2, lo/hi byte, mode 0 (interrupt on terminal count)
        ports.outb(0x42, static_cast<std::uint8_t>(kCount & 0xFFU));
        ports.outb(0x42, static_cast<std::uint8_t>(kCount >> 8U));
        ports.outb(kGate, static_cast<std::uint8_t>(gate_off | 0x01U));
        const std::uint64_t start = ports.rdtsc();
        bool done = false;
        for (std::uint32_t i = 0; i < 100'000'000 && !done; ++i) {
            done = (ports.inb(kGate) & 0x20U) != 0;
        }
        const std::uint64_t end = ports.rdtsc();
        ports.outb(kGate, gate_off);
        if (!done) {
            return std::unexpected(TscError::Timeout);
        }
        best = std::min(best, end - start);
    }
    return best * 1000 / kWindowMs;
}

}  // namespace aios::kernel::time

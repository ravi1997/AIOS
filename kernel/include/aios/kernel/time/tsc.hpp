#pragma once

// The time-stamp counter: whether it is invariant, its frequency measured against PIT channel 2,
// and cycle-to-nanosecond conversion. Hardware-free behind a Ports type (inb, outb, rdtsc, pause),
// so it is tested hosted.

#include <algorithm>
#include <cstdint>
#include <expected>

namespace aios::kernel::time {

enum class TscError : std::uint8_t {
    Timeout,   // PIT channel 2's output never rose
    Unstable,  // no countdown could be bracketed tightly enough (delays kept hitting the reads)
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

/// The TSC frequency in Hz, measured against countdowns of PIT channel 2 (gated through port
/// 0x61, mode 0, 1.193182 MHz, 11931 ticks = about 10 ms). Each end of a countdown is bracketed by
/// TSC reads: the start between the reads just before and just after raising the gate, the end
/// between the read before the last poll that saw the output low and the read after the poll that
/// saw it high. A countdown whose brackets leave more than 0.2% of uncertainty (a descheduled vCPU,
/// an SMI, slow polls) is rejected; of up to 8 attempts, the first 3 accepted are kept and the
/// tightest one gives the frequency. Run with interrupts off; ports.rdtsc() must be ordered
/// (lfence). Timeout when the output never rises, Unstable when no countdown was accepted.
template <class Ports>
std::expected<std::uint64_t, TscError> calibrate_tsc(Ports& ports) {
    constexpr std::uint16_t kGate = 0x61;
    constexpr std::uint64_t kPitHz = 1'193'182;
    constexpr std::uint16_t kCount = 11'931;
    constexpr int kAttempts = 8;
    constexpr int kWanted = 3;
    constexpr std::uint64_t kToleranceDivisor = 500;  // 0.2%
    int accepted = 0;
    std::uint64_t best_width = UINT64_MAX;
    std::uint64_t best_cycles = 0;
    for (int attempt = 0; attempt < kAttempts && accepted < kWanted; ++attempt) {
        // Channel 2 holds while its gate is low: program it gated off, then raise the gate.
        const auto gate_off = static_cast<std::uint8_t>(ports.inb(kGate) & 0xFCU);  // speaker off
        ports.outb(kGate, gate_off);
        ports.outb(0x43, 0xB0);  // channel 2, lo/hi byte, mode 0 (interrupt on terminal count)
        ports.outb(0x42, static_cast<std::uint8_t>(kCount & 0xFFU));
        ports.outb(0x42, static_cast<std::uint8_t>(kCount >> 8U));
        const std::uint64_t start_low = ports.rdtsc();
        ports.outb(kGate, static_cast<std::uint8_t>(gate_off | 0x01U));
        const std::uint64_t start_high = ports.rdtsc();
        std::uint64_t before_low_poll = start_high;  // before the last poll that saw OUT2 low
        std::uint64_t before_poll = start_high;
        bool done = false;
        for (std::uint32_t i = 0; i < 100'000'000 && !done; ++i) {
            before_low_poll = before_poll;
            before_poll = ports.rdtsc();
            done = (ports.inb(kGate) & 0x20U) != 0;
        }
        const std::uint64_t end_high = ports.rdtsc();
        ports.outb(kGate, gate_off);
        if (!done) {
            return std::unexpected(TscError::Timeout);
        }
        // The countdown lasted between end_low - start_high and end_high - start_low cycles.
        const std::uint64_t end_low = before_low_poll;
        if (end_low <= start_high) {
            continue;
        }
        const std::uint64_t shortest = end_low - start_high;
        const std::uint64_t width = (end_high - start_low) - shortest;
        if (width > shortest / kToleranceDivisor) {
            continue;
        }
        ++accepted;
        if (width < best_width) {
            best_width = width;
            best_cycles = shortest + width / 2;
        }
    }
    if (accepted == 0) {
        return std::unexpected(TscError::Unstable);
    }
    return best_cycles / kCount * kPitHz + best_cycles % kCount * kPitHz / kCount;
}

}  // namespace aios::kernel::time

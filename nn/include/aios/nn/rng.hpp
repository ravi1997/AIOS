#pragma once

#include <bit>
#include <cstdint>

namespace aios::nn {

/// SplitMix64: a tiny, fully specified generator, so a seed means the same numbers everywhere.
/// (std::uniform_*_distribution are implementation-defined and would break replay.)
class SplitMix64 {
public:
    explicit constexpr SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}

    constexpr std::uint64_t next() noexcept {
        state_ += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31U);
    }

    /// Uniform in [0, 1) with 24 random bits: exact in float, no rounding involved.
    constexpr float uniform() noexcept { return static_cast<float>(next() >> 40U) * 0x1p-24F; }

private:
    std::uint64_t state_;
};

}  // namespace aios::nn

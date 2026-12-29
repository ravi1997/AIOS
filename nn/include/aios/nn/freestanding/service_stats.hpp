#pragma once

// Request counts of an NN service (roadmap M5.56). Each server counts every request it answers
// under its work tag, by the status of the reply, and reports the counts on its kStatsTag: a
// client or a monitor can see how much a service refused or could not parse without reading
// its console. Info, stats and stop requests are not counted. Freestanding: no std, no heap.

#include <cstdint>

namespace aios::nn::fs {

/// The reply statuses every NN service shares.
inline constexpr std::uint32_t kServiceOk = 0;
inline constexpr std::uint32_t kServiceRefused = 1;
inline constexpr std::uint32_t kServiceBadRequest = 2;

struct ServiceStats {
    std::uint64_t answered = 0;   ///< kServiceOk
    std::uint64_t refused = 0;    ///< kServiceRefused: well formed, but the model cannot read it
    std::uint64_t malformed = 0;  ///< kServiceBadRequest or any status a server should never send
    /// Model steps the counted replies reported (M5.75), saturating at UINT64_MAX; 0 for a service
    /// whose replies carry no step count.
    std::uint64_t model_steps = 0;
};

/// Adds one reply to `s` by its status, and the model steps it reported (M5.75).
constexpr void count(ServiceStats& s, std::uint32_t status, std::uint32_t steps = 0) noexcept {
    s.model_steps = s.model_steps > UINT64_MAX - steps ? UINT64_MAX : s.model_steps + steps;
    if (status == kServiceOk) {
        ++s.answered;
    } else if (status == kServiceRefused) {
        ++s.refused;
    } else {
        ++s.malformed;
    }
}

}  // namespace aios::nn::fs

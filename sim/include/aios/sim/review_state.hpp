#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace aios::sim::detail {

/// Normalizes saved review state before a review takes it back (review of #664): drops repeated
/// entries, and a suggestion the same as a dismissal (the user's dismissal wins). Keeps order.
template <typename Idle>
void normalize_review_state(std::vector<Idle>& pending, std::vector<Idle>& dismissed) {
    const auto dedupe = [](std::vector<Idle>& v) {
        std::vector<Idle> kept;
        kept.reserve(v.size());
        for (const Idle& i : v) {
            if (!std::ranges::contains(kept, i)) {
                kept.push_back(i);
            }
        }
        v = std::move(kept);
    };
    dedupe(dismissed);
    dedupe(pending);
    std::erase_if(pending, [&](const Idle& i) { return std::ranges::contains(dismissed, i); });
}

}  // namespace aios::sim::detail

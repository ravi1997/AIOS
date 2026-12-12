#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <utility>

#include "aios/nn/governed_tunable.hpp"

/// Shadow mode and offline tuning (roadmap M5.9). Learning never touches a live value: it picks a
/// candidate (grid_search), the candidate runs in shadow next to the active value on the same samples,
/// and only a candidate that beats the active value on the tunable's declared metric becomes a
/// Proposal. That Proposal still has to pass the Governor and GovernedTunable::commit, which enforce
/// the bounds again. Scores are summed in sample order in double, so a shadow run replays exactly.
namespace aios::nn {

enum class ShadowError : std::uint8_t {
    CandidateOutOfBounds,  ///< the candidate is NaN or outside [lo, hi]
    NonFiniteScore,        ///< the metric returned NaN or an infinity; the sample is not counted
    NotEnoughSamples,      ///< fewer samples than asked for (or none at all)
    NoImprovement,         ///< the candidate does not beat the active value by the margin
    Stale,                 ///< the tunable changed since the shadow started
};

/// Higher is better. Must be deterministic: the same value and sample always give the same score.
template <class T, class Sample>
using ShadowMetric = std::function<double(T, const Sample&)>;

template <class T, class Sample>
class Shadow {
public:
    /// Shadows `candidate` against `tunable`'s current value. `tunable` must outlive the Shadow.
    [[nodiscard]] static std::expected<Shadow, ShadowError> start(const GovernedTunable<T>& tunable, T candidate,
                                                                  ShadowMetric<T, Sample> metric) {
        const auto& t = tunable.tunable();
        if (!(t.lo() <= candidate && candidate <= t.hi())) {  // also refuses NaN
            return std::unexpected(ShadowError::CandidateOutOfBounds);
        }
        return Shadow(tunable, candidate, std::move(metric));
    }

    /// Scores one sample under both values. Nothing outside the Shadow changes.
    std::expected<void, ShadowError> observe(const Sample& s) {
        const double a = metric_(baseline_, s);
        const double c = metric_(candidate_, s);
        if (!std::isfinite(a) || !std::isfinite(c)) {
            return std::unexpected(ShadowError::NonFiniteScore);
        }
        active_sum_ += a;
        candidate_sum_ += c;
        ++samples_;
        return {};
    }

    [[nodiscard]] std::size_t samples() const noexcept { return samples_; }
    [[nodiscard]] T candidate() const noexcept { return candidate_; }
    [[nodiscard]] double active_mean() const noexcept { return mean(active_sum_); }
    [[nodiscard]] double candidate_mean() const noexcept { return mean(candidate_sum_); }

    /// A Proposal to adopt the candidate, only after at least `min_samples` samples and only if its mean
    /// score beats the active value's by more than `margin`. It still needs the Governor to take effect.
    [[nodiscard]] std::expected<core::Proposal<core::StepSpec>, ShadowError> propose(std::size_t min_samples,
                                                                                     double margin, core::StepId step,
                                                                                     core::JudgeId judge,
                                                                                     core::Budget cost) const {
        if (samples_ == 0 || samples_ < min_samples) {
            return std::unexpected(ShadowError::NotEnoughSamples);
        }
        if (tunable_->tunable().value() != baseline_ || tunable_->tunable().history().size() != version_) {
            return std::unexpected(ShadowError::Stale);
        }
        if (!(candidate_mean() > active_mean() + margin)) {
            return std::unexpected(ShadowError::NoImprovement);
        }
        auto p = tunable_->propose(candidate_, step, judge, cost);
        if (!p) {
            return std::unexpected(ShadowError::CandidateOutOfBounds);
        }
        return std::move(*p);
    }

private:
    Shadow(const GovernedTunable<T>& tunable, T candidate, ShadowMetric<T, Sample> metric)
        : tunable_(&tunable),
          metric_(std::move(metric)),
          baseline_(tunable.tunable().value()),
          candidate_(candidate),
          version_(tunable.tunable().history().size()) {}

    [[nodiscard]] double mean(double sum) const noexcept {
        return samples_ == 0 ? 0.0 : sum / static_cast<double>(samples_);
    }

    const GovernedTunable<T>* tunable_;
    ShadowMetric<T, Sample> metric_;
    T baseline_;
    T candidate_;
    std::size_t version_;  ///< history length at start: a change and its revert still make the shadow stale
    double active_sum_{0.0};
    double candidate_sum_{0.0};
    std::size_t samples_{0};
};

/// The value in [lo, hi] with the best mean score on `train`, trying the default and `steps` + 1 evenly
/// spaced points from lo to hi. The default wins ties, then the lower point, so the result moves off the
/// default only for a strict improvement. Every point is clamped into the bounds.
template <class T, class Sample>
[[nodiscard]] std::expected<T, ShadowError> grid_search(const Tunable<T>& t, std::span<const Sample> train,
                                                        const ShadowMetric<T, Sample>& metric, std::size_t steps) {
    if (train.empty()) {
        return std::unexpected(ShadowError::NotEnoughSamples);
    }
    auto score = [&](T v) -> std::expected<double, ShadowError> {
        double sum = 0.0;
        for (const auto& s : train) {
            const double x = metric(v, s);
            if (!std::isfinite(x)) {
                return std::unexpected(ShadowError::NonFiniteScore);
            }
            sum += x;
        }
        return sum;
    };
    T best = t.default_value();
    auto best_score = score(best);
    if (!best_score) {
        return std::unexpected(best_score.error());
    }
    const auto n = std::max<std::size_t>(steps, 1);
    const auto lo = static_cast<long double>(t.lo());
    const long double span = static_cast<long double>(t.hi()) - lo;
    for (std::size_t i = 0; i <= n; ++i) {
        long double x = lo + (span * static_cast<long double>(i) / static_cast<long double>(n));
        if constexpr (std::integral<T>) {
            x = std::round(x);
        }
        const T v = std::clamp(static_cast<T>(x), t.lo(), t.hi());
        auto s = score(v);
        if (!s) {
            return std::unexpected(s.error());
        }
        if (*s > *best_score) {
            best = v;
            best_score = s;
        }
    }
    return best;
}

}  // namespace aios::nn

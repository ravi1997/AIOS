#include "aios/nn/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "aios/nn/math.hpp"
#include "aios/nn/reduce.hpp"

namespace aios::nn {

std::uint32_t sample(std::span<const float> logits, const SamplingConfig& config, SplitMix64& rng) {
    if (logits.empty()) {
        throw std::invalid_argument("aios::nn::sample: no logits");
    }
    const bool temperature_ok = std::isfinite(config.temperature) && config.temperature >= 0.0F;
    if (!temperature_ok) {
        throw std::invalid_argument("aios::nn::sample: temperature must be finite and >= 0");
    }
    if (std::ranges::any_of(logits, [](float x) { return std::isnan(x); })) {
        throw std::domain_error("aios::nn::sample: NaN logit");
    }
    // Rank by logit, highest first, lowest id first on ties: a total order, so the result is unique.
    std::vector<std::uint32_t> order(logits.size());
    std::ranges::iota(order, 0U);
    std::ranges::sort(order, [&](std::uint32_t a, std::uint32_t b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    if (config.temperature == 0.0F || config.top_k == 1) {
        return order.front();
    }
    const std::size_t k = config.top_k == 0 || config.top_k > order.size() ? order.size() : config.top_k;
    order.resize(k);
    std::ranges::sort(order);  // candidates in ascending id order from here on
    float top = -std::numeric_limits<float>::infinity();
    for (const std::uint32_t id : order) {
        top = logits[id] > top ? logits[id] : top;
    }
    if (std::isinf(top)) {
        // All -inf: nothing to weigh. Any +inf: it takes all the mass; the lowest such id wins.
        return top < 0.0F ? order.front()
                          : *std::ranges::find_if(order, [&](std::uint32_t id) { return logits[id] == top; });
    }
    std::vector<float> w(k);
    for (std::size_t i = 0; i < k; ++i) {
        // In double, so (logit - top) cannot overflow before the division (e.g. -FLT_MAX - FLT_MAX);
        // anything below -200 is far past exp's underflow, so clamping keeps the conversion defined.
        double z = (static_cast<double>(logits[order[i]]) - static_cast<double>(top)) /
                   static_cast<double>(config.temperature);
        z = z < -200.0 ? -200.0 : z;
        w[i] = math::exp(static_cast<float>(z));
    }
    const float total = ref::sum(std::span<const float>(w));
    const float u = rng.uniform();
    float running = 0.0F;
    for (std::size_t i = 0; i < k; ++i) {
        running = running + (w[i] / total);
        if (u < running) {
            return order[i];
        }
    }
    return order.back();
}

}  // namespace aios::nn

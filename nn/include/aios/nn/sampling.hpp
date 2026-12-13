#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "aios/nn/rng.hpp"
#include "aios/nn/tensor.hpp"

/// Sampling beyond greedy (roadmap M5.23). A draw depends only on the logits, the settings and the
/// SplitMix64 state, and every step is fixed-order float arithmetic with the in-house exp, so a
/// generation is replayed exactly from its recorded seed and settings.
namespace aios::nn {

struct SamplingConfig {
    float temperature = 1.0F;  ///< 0 means greedy (arg-max, lowest id on ties); must be finite and >= 0
    std::size_t top_k = 0;     ///< keep only the k highest logits (lowest id first on ties); 0 keeps all
};

/// One token from a row of logits. Candidates are the top_k logits; their probabilities are
/// softmax(logit / temperature) and the token is the first candidate, in ascending id order, whose
/// running sum of probabilities exceeds rng.uniform() (the last candidate if rounding leaves none).
/// Throws std::invalid_argument on empty logits or a bad temperature, std::domain_error on a NaN
/// logit. Greedy (temperature 0 or top_k 1) consumes no random numbers.
[[nodiscard]] std::uint32_t sample(std::span<const float> logits, const SamplingConfig& config, SplitMix64& rng);

/// generate() with sampling: appends n tokens (or until max_seq), each drawn from the last row of
/// model.forward(sequence). Works with any model that has forward() and config(), such as
/// TinyTransformer and Q8Transformer. The same model, prompt, settings and seed give the same tokens.
template <class Model>
[[nodiscard]] std::vector<std::uint32_t> generate_sampled(const Model& model, std::span<const std::uint32_t> prompt,
                                                          std::size_t n, const SamplingConfig& config,
                                                          std::uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<std::uint32_t> seq(prompt.begin(), prompt.end());
    // forward() validates the prompt first, even when n == 0 or the prompt already fills max_seq,
    // so rejection never depends on n; its logits feed the first draw.
    Tensor logits = model.forward(prompt);
    for (std::size_t step = 0; step < n && seq.size() < model.config().max_seq; ++step) {
        if (step > 0) {
            logits = model.forward(seq);
        }
        const std::size_t vocab = logits.shape()[1];
        seq.push_back(sample(logits.data().subspan((seq.size() - 1) * vocab, vocab), config, rng));
    }
    return seq;
}

}  // namespace aios::nn

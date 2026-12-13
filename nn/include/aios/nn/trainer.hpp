#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "aios/nn/tensor.hpp"
#include "aios/nn/transformer.hpp"

/// Deterministic training of TinyTransformer (roadmap M5.20c): Adam on the gradients of
/// transformer_grad.hpp. Every update is plain IEEE arithmetic in a fixed order (no FMA, correctly
/// rounded sqrt, bias corrections from repeated products), so the same model, data and settings give
/// bit-identical weights on every compiler and backend; a trained file's hash can be pinned.
/// Training changes the weights, so KV caches made before a step are refused afterwards.
namespace aios::nn {

struct AdamConfig {
    float lr = 1e-2F;
    float beta1 = 0.9F;
    float beta2 = 0.999F;
    float eps = 1e-8F;
};

class Trainer {
public:
    /// Trains `model` in place; the model must outlive the trainer. Throws std::invalid_argument unless
    /// lr > 0, 0 <= beta1, beta2 < 1 and eps > 0.
    Trainer(TinyTransformer& model, AdamConfig config);

    /// One Adam step on the next-token loss of (tokens, targets); returns the loss before the step.
    /// Same input rules as loss_and_gradients. Throws std::domain_error, leaving the weights unchanged,
    /// if the loss or a gradient is not finite.
    float step(std::span<const std::uint32_t> tokens, std::span<const std::uint32_t> targets);

    [[nodiscard]] std::size_t steps() const noexcept { return t_; }

private:
    TinyTransformer& model_;
    AdamConfig config_;
    std::vector<Tensor> m_;  ///< first moments, parameters() order
    std::vector<Tensor> v_;  ///< second moments
    std::size_t t_{0};
    float beta1_t_{1.0F};  ///< beta1^t
    float beta2_t_{1.0F};  ///< beta2^t
};

/// Language-model training on one token stream: each step takes the next window of seq_len + 1
/// tokens (wrapping to the start), predicting tokens[i + 1] from tokens[0..i]. Returns every step's
/// loss. Throws std::invalid_argument unless 1 <= seq_len <= max_seq and the stream holds more than
/// seq_len tokens.
std::vector<float> train_language_model(Trainer& trainer, std::span<const std::uint32_t> stream, std::size_t seq_len,
                                        std::size_t steps);

}  // namespace aios::nn

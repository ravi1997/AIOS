#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "aios/nn/tensor.hpp"
#include "aios/nn/transformer.hpp"

/// Gradients of the whole TinyTransformer (roadmap M5.20b): a forward pass that keeps its activations,
/// then the backward passes of attention_grad.hpp and of every matmul, residual and embedding. Same
/// arithmetic as TinyTransformer::forward (the logits match it bit for bit) and canonical reductions
/// throughout, so a gradient, like a forward pass, is reproducible on every compiler and backend.
namespace aios::nn {

struct TransformerGrad {
    float loss{0.0F};           ///< mean next-token cross-entropy
    std::vector<Tensor> grads;  ///< d loss / d parameter, in TinyTransformer::parameters() order and shapes
};

/// Mean over rows of -log softmax(logits[i])[targets[i]], with the in-house log; the per-row terms
/// are summed canonically. Throws std::invalid_argument unless logits is [targets.size(), vocab] with
/// at least one row and every target < vocab.
[[nodiscard]] float cross_entropy(const Tensor& logits, std::span<const std::uint32_t> targets);

/// Loss and gradients for predicting targets[i] at position i of tokens. Throws std::invalid_argument
/// on tokens that forward() refuses, targets of another length, or a target >= vocab.
[[nodiscard]] TransformerGrad loss_and_gradients(const TinyTransformer& model, std::span<const std::uint32_t> tokens,
                                                 std::span<const std::uint32_t> targets);

}  // namespace aios::nn

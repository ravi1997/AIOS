#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "aios/nn/tensor.hpp"

namespace aios::nn {

/// Hidden-layer nonlinearity. The output layer is always linear (logits).
enum class Activation : unsigned char { Relu, Tanh };

/// One fully connected layer: y = x * w + b, with w of shape [in, out] and b of shape [out].
struct Dense {
    Tensor w;
    Tensor b;
};

/// Multilayer perceptron classifier with softmax cross-entropy loss, trained by plain SGD (roadmap M5.4).
/// Everything is built from the scalar reference backend and in-house math, so a seed and a data order
/// determine every bit of the trained weights.
class Mlp {
public:
    /// sizes = {inputs, hidden..., classes}; at least two entries. Weights are Xavier-uniform from seed,
    /// biases start at zero.
    Mlp(std::span<const std::size_t> sizes, Activation activation, std::uint64_t seed);

    /// Logits [batch, classes] for inputs [batch, inputs]. Throws std::invalid_argument on a shape mismatch.
    [[nodiscard]] Tensor forward(const Tensor& x) const;
    /// forward for sparse inputs such as hashed feature vectors (roadmap M5.125): on the reference backend
    /// (avx2::available() false) the first layer adds only the terms whose input is nonzero, through
    /// ref::sparse_matmul; on AVX2 it is forward. Bit-identical to forward when first_layer_finite(); a
    /// caller that cannot vouch for that calls forward. Same exceptions as forward.
    [[nodiscard]] Tensor forward_sparse(const Tensor& x) const;
    /// True when every weight of the first layer is finite, the condition forward_sparse needs. Checked
    /// once by owners whose weights no longer change, such as the IntentClassifier and the SlotTagger.
    [[nodiscard]] bool first_layer_finite() const noexcept;
    /// Mean cross-entropy of the batch against labels (one class index per row).
    [[nodiscard]] float loss(const Tensor& x, std::span<const std::size_t> labels) const;
    /// d loss / d parameters, one Dense per layer.
    [[nodiscard]] std::vector<Dense> gradients(const Tensor& x, std::span<const std::size_t> labels) const;
    /// One SGD step: parameter = parameter - lr * gradient. Returns the loss before the step.
    float train_step(const Tensor& x, std::span<const std::size_t> labels, float lr);

    [[nodiscard]] std::span<const Dense> layers() const noexcept { return layers_; }
    [[nodiscard]] std::span<Dense> mutable_layers() noexcept { return layers_; }
    [[nodiscard]] Activation activation() const noexcept { return activation_; }
    /// FNV-1a over the bit patterns of every parameter, in layer order (w then b). Identifies a model.
    [[nodiscard]] std::uint64_t param_hash() const noexcept;

private:
    struct Trace;
    [[nodiscard]] Trace run(const Tensor& x, bool sparse_input = false) const;
    [[nodiscard]] float loss_and_grad(const Tensor& x, std::span<const std::size_t> labels,
                                      std::vector<Dense>* grads) const;

    std::vector<Dense> layers_;
    Activation activation_;
};

}  // namespace aios::nn

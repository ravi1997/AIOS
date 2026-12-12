#pragma once

#include "aios/nn/tensor.hpp"

/// Backward passes of the transformer primitives (roadmap M5.20a), the first step towards training
/// TinyTransformer in-repo. Each takes the forward inputs and the gradient of the loss with respect to
/// the forward output, and returns gradients with respect to the inputs. Every sum is a canonical
/// reduction (reduce.hpp) and the transcendentals come from math.hpp, so gradients are bit-exact
/// across compilers and backends, like the forward passes. All throw std::invalid_argument on a shape
/// mismatch.
namespace aios::nn::ref {

/// dx for y = softmax_rows(x), given y itself: dx = y * (dy - rowsum(dy * y)).
[[nodiscard]] Tensor softmax_rows_backward(const Tensor& y, const Tensor& dy);

struct RmsNormGrad {
    Tensor dx;
    Tensor dgain;  ///< [cols], summed over rows
};
[[nodiscard]] RmsNormGrad rms_norm_rows_backward(const Tensor& x, const Tensor& gain, float eps, const Tensor& dy);

struct AttentionGrad {
    Tensor dq;
    Tensor dk;
    Tensor dv;
};
/// Gradients of causal_attention(q, k, v); recomputes the attention weights from q and k.
[[nodiscard]] AttentionGrad causal_attention_backward(const Tensor& q, const Tensor& k, const Tensor& v,
                                                      const Tensor& dout);

/// dx for y = x * sigmoid(x) elementwise: dy * s * (1 + x * (1 - s)).
[[nodiscard]] Tensor silu_backward(const Tensor& x, const Tensor& dy);

}  // namespace aios::nn::ref

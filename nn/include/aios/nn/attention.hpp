#pragma once

#include "aios/nn/tensor.hpp"

/// Transformer building blocks on the scalar reference backend (roadmap M5.16a). Every reduction uses
/// the canonical order of reduce.hpp and every transcendental comes from math.hpp.
namespace aios::nn::ref {

/// Row-wise softmax of a [rows, cols] tensor: exp(x - row max) / canonical sum. -inf entries get 0,
/// and a row that is entirely -inf gets all-zero weights.
[[nodiscard]] Tensor softmax_rows(const Tensor& x);

/// Row-wise RMSNorm: y = x / sqrt(mean(x^2) + eps) * gain, gain of shape [cols].
/// Throws std::invalid_argument on a shape mismatch.
[[nodiscard]] Tensor rms_norm_rows(const Tensor& x, const Tensor& gain, float eps);

/// Single-head causal self-attention: softmax(q k^T / sqrt(d) with j > i masked to -inf) v.
/// q and k are [t, d] with d > 0, v is [t, dv]; the result is [t, dv]. Output row i reduces over
/// rows 0..i of v only, so later values (even NaN or inf) never affect it. Throws std::invalid_argument
/// on a shape mismatch or d == 0.
[[nodiscard]] Tensor causal_attention(const Tensor& q, const Tensor& k, const Tensor& v);

}  // namespace aios::nn::ref

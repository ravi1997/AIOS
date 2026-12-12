#pragma once

#include <expected>

#include "aios/nn/tensor.hpp"

/// Scalar reference backend. Its evaluation order is the specification: every multiply and add
/// rounds separately (no FMA contraction) and reductions run in the order documented per function.
/// TODO(roadmap M5.10): fix a NaN policy. Today a computed NaN carries whatever bits the hardware
/// produces (x86 scalar and SSE/AVX agree), so bit-exact replay holds per architecture, not across them.
namespace aios::nn::ref {

/// Elementwise a + b; shapes must be equal.
[[nodiscard]] std::expected<Tensor, TensorError> add(const Tensor& a, const Tensor& b);
/// Elementwise a * b; shapes must be equal.
[[nodiscard]] std::expected<Tensor, TensorError> mul(const Tensor& a, const Tensor& b);
/// Every element times s.
[[nodiscard]] Tensor scale(const Tensor& a, float s);
/// max(x, 0) elementwise; negative inputs and -0 become +0.
[[nodiscard]] Tensor relu(const Tensor& a);
/// [m,k] x [k,n] -> [m,n]. Each output is the canonical dot (see reduce.hpp) of row i of a and column j of b.
[[nodiscard]] std::expected<Tensor, TensorError> matmul(const Tensor& a, const Tensor& b);
/// Canonical sum (see reduce.hpp) of all elements in row-major order.
[[nodiscard]] float sum(const Tensor& a) noexcept;
/// [m,n] -> [n,m].
[[nodiscard]] std::expected<Tensor, TensorError> transpose(const Tensor& a);

}  // namespace aios::nn::ref

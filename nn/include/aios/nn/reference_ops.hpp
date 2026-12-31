#pragma once

#include <expected>

#include "aios/nn/arena.hpp"
#include "aios/nn/tensor.hpp"

/// Scalar reference backend. Its evaluation order is the specification: every multiply and add
/// rounds separately (no FMA contraction) and reductions run in the order documented per function.
/// NaN policy: every NaN result is kCanonicalNaN (see reduce.hpp), from reductions (sum, dot, matmul)
/// and elementwise ops (add, mul, scale) alike, so no hardware NaN payload or sign leaks into replay.
/// relu maps NaN to +0.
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
/// matmul that adds only the terms whose a entry is nonzero (roadmap M5.125), for sparse inputs such as
/// hashed feature vectors. Each kept term stays in its block and lane of the canonical dot, and a lane
/// starts at +0 and never turns -0, so when every element of b is finite (all_finite) the skipped terms
/// were all +-0 and the result is bit-identical to matmul. A non-finite b would make a skipped 0 * inf a
/// NaN, so callers check b first. Same errors as matmul.
[[nodiscard]] std::expected<Tensor, TensorError> sparse_matmul(const Tensor& a, const Tensor& b);
/// True when no element of a is an infinity or a NaN.
[[nodiscard]] bool all_finite(const Tensor& a) noexcept;
/// Canonical sum (see reduce.hpp) of all elements in row-major order.
[[nodiscard]] float sum(const Tensor& a) noexcept;
/// [m,n] -> [n,m].
[[nodiscard]] std::expected<Tensor, TensorError> transpose(const Tensor& a);

/// Allocation-free forms (roadmap M5.12b): the same arithmetic in the same order, written into a
/// caller-provided view (typically carved from an Arena), so results are bit-identical to the forms
/// above. ShapeMismatch when the output shape is wrong or a view's storage size differs from its
/// shape. Elementwise kernels may write in place (output storage == input storage) but refuse any
/// other overlap; matmul_into and transpose_into refuse every overlap. Both give TensorError::Overlap.
[[nodiscard]] std::expected<void, TensorError> add_into(ConstTensorView a, ConstTensorView b, TensorView out);
[[nodiscard]] std::expected<void, TensorError> mul_into(ConstTensorView a, ConstTensorView b, TensorView out);
[[nodiscard]] std::expected<void, TensorError> scale_into(ConstTensorView a, float s, TensorView out);
[[nodiscard]] std::expected<void, TensorError> relu_into(ConstTensorView a, TensorView out);
[[nodiscard]] std::expected<void, TensorError> matmul_into(ConstTensorView a, ConstTensorView b, TensorView out);
[[nodiscard]] std::expected<void, TensorError> transpose_into(ConstTensorView a, TensorView out);

}  // namespace aios::nn::ref

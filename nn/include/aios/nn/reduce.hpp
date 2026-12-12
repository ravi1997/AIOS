#pragma once

#include <cstddef>
#include <span>

/// The canonical reduction order (roadmap M5.2). Every backend, at every SIMD width and thread count,
/// must reproduce it bit for bit:
///
///  1. The input is cut into blocks of kReduceBlock elements (the last may be short).
///  2. Inside a block, element i goes to lane (i mod kReduceLanes). Each lane starts at +0 and adds its
///     elements in ascending index order.
///  3. The lanes are folded by a halving tree: for h = 8, 4, 2, 1: lane[l] = lane[l] + lane[l + h].
///     lane[0] is the block's partial.
///  4. Block partials are added in ascending block order, starting from +0.
///
/// A W-wide SIMD unit (W dividing kReduceLanes) keeps kReduceLanes / W registers; step 3 is a vector add
/// of register halves followed by an in-register fold. Threads may take any blocks, because partials are
/// combined in block order only after every block is done.
namespace aios::nn {

inline constexpr std::size_t kReduceLanes = 16;
inline constexpr std::size_t kReduceBlock = 4096;
static_assert(kReduceBlock % kReduceLanes == 0);

namespace ref {

/// Canonical sum of x. The sum of nothing is +0.
[[nodiscard]] float sum(std::span<const float> x) noexcept;

/// Canonical sum of the rounded products a[i] * b[i] (no fused multiply-add).
/// Throws std::invalid_argument when the lengths differ: that is a programming error, not input.
[[nodiscard]] float dot(std::span<const float> a, std::span<const float> b);

/// Canonical sum of n elements read at x[i * stride], e.g. a matrix column.
[[nodiscard]] float sum_strided(const float* x, std::size_t stride, std::size_t n) noexcept;

/// Canonical dot of n elements read at a[i * stride_a] and b[i * stride_b], for strided views such as
/// matrix columns. The caller guarantees every index is in range.
[[nodiscard]] float dot_strided(const float* a, std::size_t stride_a, const float* b, std::size_t stride_b,
                                std::size_t n) noexcept;

}  // namespace ref
}  // namespace aios::nn

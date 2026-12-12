#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "aios/nn/tensor.hpp"

/// Int8 quantization (roadmap M5.14). Symmetric, one float scale per row, values in [-127, 127].
/// Dot products accumulate in int32, which is exact and associative, so every backend and every
/// summation order gives the same bits. Only the final rescale is floating point, in a fixed order:
/// (float(acc) * scale_x) * scale_w.
namespace aios::nn {

/// Longest dot product whose int32 accumulator cannot overflow: k * 127 * 127 < 2^31.
inline constexpr std::size_t kMaxQuantK = 133'144;

struct QuantizedMatrix {
    std::size_t rows{0};
    std::size_t cols{0};
    std::vector<std::int8_t> values;  ///< row-major, rows * cols
    std::vector<float> scales;        ///< value = q * scales[row]; 0 for an all-zero row
};

/// scale = max|row| / 127, q = x / scale rounded half away from zero. A row whose scale underflows
/// to 0 (all zero, or tiny subnormals) gets scale 0 and values 0. Throws std::invalid_argument on a
/// rank other than 2 or a non-finite element. The functions below throw std::invalid_argument when a
/// matrix's storage does not match its dimensions (values = rows * cols, scales = rows).
[[nodiscard]] QuantizedMatrix quantize_rows(const Tensor& x);
[[nodiscard]] Tensor dequantize(const QuantizedMatrix& q);

/// Exact int32 dot of row i of a with row j of b (equal cols, i < a.rows, j < b.rows).
[[nodiscard]] std::int32_t int_dot(const QuantizedMatrix& a, std::size_t i, const QuantizedMatrix& b, std::size_t j);

/// x [m, k] times the transpose of w_t [n, k] (weights stored one output per row) -> [m, n].
/// Activations are quantized per row on the fly. Throws std::invalid_argument on a width mismatch or
/// k > kMaxQuantK.
[[nodiscard]] Tensor qmatmul(const Tensor& x, const QuantizedMatrix& w_t);

}  // namespace aios::nn

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>
#include <vector>

#include "aios/nn/gguf.hpp"
#include "aios/nn/tensor.hpp"

/// Weights kept in ggml Q4_0 blocks (roadmap M5.30a): about an eighth of the memory of F32. Each block
/// of kQ4Block elements along a row has one F16 scale d and 32 unsigned 4-bit codes q, and
/// element = (q - 8) * d, exact in float (an 11-bit significand times a 4-bit integer). q4_matmul
/// dequantises one weight row at a time and takes the canonical dot (reduce.hpp), so it is
/// bit-identical to dequantise-then-matmul on every backend that matches the reference.
namespace aios::nn {

inline constexpr std::size_t kQ4Block = 32;

struct Q4Matrix {
    std::size_t rows{0};
    std::size_t cols{0};                ///< a multiple of kQ4Block
    std::vector<std::uint16_t> scales;  ///< F16 bit patterns, rows * cols / kQ4Block, row-major blocks
    /// ggml layout: 16 bytes per block; byte j holds element j in its low nibble and element j + 16 in
    /// its high nibble. rows * cols / 2 bytes.
    std::vector<std::uint8_t> quants;
};

/// True when cols is a whole number of blocks and the storage sizes match the dimensions.
[[nodiscard]] bool well_formed(const Q4Matrix& w) noexcept;

/// [rows, cols] in F32. Throws std::invalid_argument when !well_formed(w).
[[nodiscard]] Tensor dequantize(const Q4Matrix& w);

/// ggml's reference Q4_0 quantiser, per block, with every float operation rounded separately: m is
/// the element of largest magnitude (the first one on ties), d = m / -8, id = 1 / d (0 when d is 0),
/// q = min(15, trunc(x * id + 8.5)), stored scale f32_to_f16(d). Throws std::invalid_argument unless
/// w has rank 2 with whole blocks per row and every element is finite.
[[nodiscard]] Q4Matrix quantize_q4_0(const Tensor& w);

/// x [m, k] times the transpose of w_t [n, k] (one output per row, as ggml stores weights) -> [m, n],
/// bit-identical to ref::matmul(x, transpose(dequantize(w_t))), NaN policy included. Scratch is one
/// row of k floats. RankMismatch unless x has rank 2; ShapeMismatch on a width mismatch or a
/// malformed w_t.
[[nodiscard]] std::expected<Tensor, TensorError> q4_matmul(const Tensor& x, const Q4Matrix& w_t);

/// Reads a Q4_0 tensor without dequantising it (M5.30b): GGUF dims {cols} or {cols, rows}. NoSuchTensor,
/// UnsupportedTensorType for any other ggml type, UnsupportedRank above 2.
[[nodiscard]] std::expected<Q4Matrix, GgufError> read_q4_0_tensor(const GgufFile& file,
                                                                  std::span<const std::uint8_t> bytes,
                                                                  std::string_view name);

}  // namespace aios::nn

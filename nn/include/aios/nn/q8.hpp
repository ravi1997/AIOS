#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>
#include <vector>

#include "aios/nn/gguf.hpp"
#include "aios/nn/tensor.hpp"

/// Weights kept in ggml Q8_0 blocks (roadmap M5.19): about a quarter of the memory of F32. Each block
/// of kQ8Block elements along a row has one F16 scale d, and element = d * q exactly in float (an 11-bit
/// significand times an 8-bit integer), so the quantised form loses nothing that dequantising keeps.
/// q8_matmul dequantises one weight row at a time and takes the canonical dot (reduce.hpp), so it is
/// bit-identical to dequantise-then-matmul on every backend that matches the reference.
namespace aios::nn {

inline constexpr std::size_t kQ8Block = 32;

struct Q8Matrix {
    std::size_t rows{0};
    std::size_t cols{0};                ///< a multiple of kQ8Block
    std::vector<std::uint16_t> scales;  ///< F16 bit patterns, rows * cols / kQ8Block, row-major blocks
    std::vector<std::int8_t> values;    ///< row-major, rows * cols
};

/// True when cols is a whole number of blocks and the storage sizes match the dimensions.
[[nodiscard]] bool well_formed(const Q8Matrix& w) noexcept;

/// [rows, cols] in F32. Throws std::invalid_argument when !well_formed(w).
[[nodiscard]] Tensor dequantize(const Q8Matrix& w);

/// ggml's reference Q8_0 quantiser, per block: d = max|x| / 127, q = round_half_away(x * (1 / d)),
/// stored scale f32_to_f16(d); an all-zero block has d = 0 and q = 0. Throws std::invalid_argument
/// unless w has rank 2 with whole blocks per row and every element is finite.
[[nodiscard]] Q8Matrix quantize_q8_0(const Tensor& w);

/// x [m, k] times the transpose of w_t [n, k] (one output per row, as ggml stores weights) -> [m, n],
/// bit-identical to ref::matmul(x, transpose(dequantize(w_t))), NaN policy included. Scratch is one
/// row of k floats. RankMismatch unless x has rank 2; ShapeMismatch on a width mismatch or a
/// malformed w_t.
[[nodiscard]] std::expected<Tensor, TensorError> q8_matmul(const Tensor& x, const Q8Matrix& w_t);

/// Reads a Q8_0 tensor without dequantising it: GGUF dims {cols} or {cols, rows}. NoSuchTensor,
/// UnsupportedTensorType for any other ggml type, UnsupportedRank above 2.
[[nodiscard]] std::expected<Q8Matrix, GgufError> read_q8_0_tensor(const GgufFile& file,
                                                                  std::span<const std::uint8_t> bytes,
                                                                  std::string_view name);

}  // namespace aios::nn

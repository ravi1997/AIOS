#pragma once

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/mlp.hpp"

/// Freestanding Q8_0 (roadmap M5.60): ggml Q8_0 blocks read in place, without the standard library
/// or the heap. The first part of M5.46: a Q8_0 step for the baked completer builds on this.
namespace aios::nn::fs {

inline constexpr std::size_t kQ8Block = 32;  ///< must equal aios::nn::kQ8Block

/// A Q8_0 matrix in borrowed storage, as aios::nn::Q8Matrix: rows x cols int8 values, row-major, and
/// one F16 scale per block of kQ8Block values along a row.
struct Q8Ref {
    const std::uint16_t* scales;
    const std::int8_t* values;
    std::size_t rows;
    std::size_t cols;  ///< a multiple of kQ8Block
};

/// aios::nn::f16_to_f32, bit for bit: exact, NaN payloads kept.
[[nodiscard]] constexpr float f16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = (std::uint32_t{h} & 0x8000U) << 16U;
    const std::uint32_t exp = (std::uint32_t{h} >> 10U) & 0x1FU;
    std::uint32_t mant = std::uint32_t{h} & 0x3FFU;
    std::uint32_t bits = 0;
    if (exp == 0x1FU) {
        bits = sign | 0x7F800000U | (mant << 13U);  // infinity or NaN, payload kept
    } else if (exp != 0) {
        bits = sign | ((exp + 112U) << 23U) | (mant << 13U);  // rebias 15 -> 127
    } else if (mant == 0) {
        bits = sign;  // signed zero
    } else {
        std::uint32_t e = 113;  // a subnormal half, mant * 2^-24: normalise
        while ((mant & 0x400U) == 0) {
            mant <<= 1U;
            --e;
        }
        bits = sign | (e << 23U) | ((mant & 0x3FFU) << 13U);
    }
    return __builtin_bit_cast(float, bits);
}

/// out[j] = x . row j of w_t (k = w_t.cols floats of x), as aios::nn::q8_matmul of one row, bit for
/// bit: each row is dequantised into row (k floats of scratch), element = scale * value exactly, then
/// the canonical dot. Returns false, writing nothing, when cols is not a whole number of blocks.
[[nodiscard]] inline bool q8_matvec(const float* x, const Q8Ref& w_t, float* row, float* out) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    if (w_t.cols % kQ8Block != 0) {
        return false;
    }
    const std::size_t blocks = w_t.cols / kQ8Block;
    for (std::size_t j = 0; j < w_t.rows; ++j) {
        for (std::size_t b = 0; b < blocks; ++b) {
            const float d = f16_to_f32(w_t.scales[(j * blocks) + b]);
            for (std::size_t i = 0; i < kQ8Block; ++i) {
                const std::size_t c = (b * kQ8Block) + i;
                row[c] = d * static_cast<float>(w_t.values[(j * w_t.cols) + c]);
            }
        }
        out[j] = dot_strided(x, 1, row, 1, w_t.cols);
    }
    return true;
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

}  // namespace aios::nn::fs

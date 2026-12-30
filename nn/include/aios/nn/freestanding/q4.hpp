#pragma once

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/mlp.hpp"
#include "aios/nn/freestanding/q8.hpp"

/// Freestanding Q4_0 (roadmap M5.72): ggml Q4_0 blocks read in place, without the standard library
/// or the heap, bit-identical to the hosted q4_matmul.
namespace aios::nn::fs {

inline constexpr std::size_t kQ4Block = 32;  ///< must equal aios::nn::kQ4Block

/// A Q4_0 matrix in borrowed storage, as aios::nn::Q4Matrix: rows x cols 4-bit codes, row-major, one
/// F16 scale per block of kQ4Block codes along a row. Byte j of a block's 16 holds element j in its
/// low nibble and element j + 16 in its high nibble; element = (code - 8) * scale.
struct Q4Ref {
    const std::uint16_t* scales;
    const std::uint8_t* quants;
    std::size_t rows;
    std::size_t cols;  ///< a multiple of kQ4Block
};

/// out[j] = x . row j of w_t, as aios::nn::q4_matmul of one row, bit for bit: each row is
/// dequantised into `row` (cols floats of scratch), then the canonical dot. Returns false, writing
/// nothing, when cols is not a whole number of blocks.
[[nodiscard]] inline bool q4_matvec(const float* x, const Q4Ref& w_t, float* row, float* out) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    if (w_t.cols % kQ4Block != 0) {
        return false;
    }
    constexpr std::size_t kHalf = kQ4Block / 2;
    const std::size_t blocks = w_t.cols / kQ4Block;
    for (std::size_t j = 0; j < w_t.rows; ++j) {
        for (std::size_t b = 0; b < blocks; ++b) {
            const std::size_t block = (j * blocks) + b;
            const float d = f16_to_f32(w_t.scales[block]);
            const std::uint8_t* qs = w_t.quants + (block * kHalf);
            float* o = row + (b * kQ4Block);
            for (std::size_t i = 0; i < kHalf; ++i) {
                const int lo = qs[i] & 0x0F;
                const int hi = qs[i] >> 4;
                o[i] = static_cast<float>(lo - 8) * d;
                o[i + kHalf] = static_cast<float>(hi - 8) * d;
            }
        }
        out[j] = dot_strided(x, 1, row, 1, w_t.cols);
    }
    return true;
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

}  // namespace aios::nn::fs

#pragma once

#include <cstddef>

// Raw-pointer entry points of the AVX2 kernels; see avx2_kernels.cpp for why the interface is this thin.
namespace aios::nn::avx2::kernels {

float sum(const float* x, std::size_t n, std::size_t block) noexcept;
float dot(const float* a, const float* b, std::size_t n, std::size_t block) noexcept;
/// out[0..7] = canonical dots of a_row with columns j..j+7 of the [k, n] matrix b.
void matmul_row8(const float* a_row, const float* b, std::size_t k, std::size_t n, std::size_t j, float* out,
                 std::size_t block) noexcept;

/// out[c] = (in[c] * inv) * gain[c] for c < n, the rounding order of ref::rms_norm_rows.
void scale_gain(const float* in, float inv, const float* gain, float* out, std::size_t n) noexcept;

/// out[i] = math::exp(x[i]) for i < n (math.hpp's sequence, eight lanes at a time). out may equal x.
void exp(const float* x, float* out, std::size_t n) noexcept;

}  // namespace aios::nn::avx2::kernels

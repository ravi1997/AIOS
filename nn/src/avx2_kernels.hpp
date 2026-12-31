#pragma once

#include <cstddef>
#include <cstdint>

// Raw-pointer entry points of the AVX2 kernels; see avx2_kernels.cpp for why the interface is this thin.
namespace aios::nn::avx2::kernels {

float sum(const float* x, std::size_t n, std::size_t block) noexcept;
float dot(const float* a, const float* b, std::size_t n, std::size_t block) noexcept;
/// out[0..7] = canonical dots of a_row with columns j..j+7 of the [k, n] matrix b.
void matmul_row8(const float* a_row, const float* b, std::size_t k, std::size_t n, std::size_t j, float* out,
                 std::size_t block) noexcept;

/// acc[j] = acc[j] + x * w[j] for j < n (one rounded product, then one add; never fused).
void axpy(float x, const float* w, float* acc, std::size_t n) noexcept;
/// dst[j] = dst[j] + src[j] for j < n.
void add_into(float* dst, const float* src, std::size_t n) noexcept;

/// out[c] = (in[c] * inv) * gain[c] for c < n, the rounding order of ref::rms_norm_rows.
void scale_gain(const float* in, float inv, const float* gain, float* out, std::size_t n) noexcept;

/// out[i] = math::exp(x[i]) for i < n (math.hpp's sequence, eight lanes at a time). out may equal x.
void exp(const float* x, float* out, std::size_t n) noexcept;

/// out[b * 32 + j] = scales[b] * float(q[b * 32 + j]) for each of `blocks` Q8_0 blocks of 32.
void dequantize_q8(const std::int8_t* q, const float* scales, std::size_t blocks, float* out) noexcept;
/// Q4_0 blocks (16 code bytes each, ggml nibble layout) into 32 floats each: float(q - 8) * scale.
void dequantize_q4(const std::uint8_t* qs, const float* scales, std::size_t blocks, float* out) noexcept;

}  // namespace aios::nn::avx2::kernels

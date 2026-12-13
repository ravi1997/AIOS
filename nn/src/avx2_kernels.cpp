// AVX2 kernels, compiled with -mavx2 (and never -mfma). Only reached after avx2::available() is true.
// This file deliberately includes no standard library headers that define inline functions: an inline
// function compiled here with AVX2 could be chosen by the linker for the whole program and fault on
// older CPUs. Plain loops and intrinsics only.
#include "avx2_kernels.hpp"

#include <cstddef>

#include <immintrin.h>

// Intrinsics are the point of this file, and std::array is avoided on purpose (see above).
// NOLINTBEGIN(portability-simd-intrinsics,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
namespace aios::nn::avx2::kernels {
namespace {

constexpr std::size_t kLanes = 16;  // must equal kReduceLanes (checked in avx2_ops.cpp)

/// Step 3 of the canonical order on lanes lo (0..7) and hi (8..15): h = 8, 4, 2, 1.
float fold(__m256 lo, __m256 hi) noexcept {
    const __m256 h8 = _mm256_add_ps(lo, hi);
    const __m128 h4 = _mm_add_ps(_mm256_castps256_ps128(h8), _mm256_extractf128_ps(h8, 1));
    const __m128 h2 = _mm_add_ps(h4, _mm_movehl_ps(h4, h4));
    const __m128 h1 = _mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1));
    return _mm_cvtss_f32(h1);
}

/// Loads count (<= 16) floats as lanes 0..15, zero padded. Adding +0 never changes a lane, and a lane
/// can never hold -0 because it starts at +0.
void load16(const float* p, std::size_t count, __m256& lo, __m256& hi) noexcept {
    if (count == kLanes) {
        lo = _mm256_loadu_ps(p);
        hi = _mm256_loadu_ps(p + 8);
        return;
    }
    alignas(32) float buf[kLanes] = {};
    for (std::size_t i = 0; i < count; ++i) {
        buf[i] = p[i];
    }
    lo = _mm256_load_ps(buf);
    hi = _mm256_load_ps(buf + 8);
}

}  // namespace

float sum(const float* x, std::size_t n, std::size_t block) noexcept {
    float total = 0.0F;
    for (std::size_t begin = 0; begin < n; begin += block) {
        const std::size_t end = (n - begin < block) ? n : begin + block;
        __m256 lo = _mm256_setzero_ps();
        __m256 hi = _mm256_setzero_ps();
        for (std::size_t i = begin; i < end; i += kLanes) {
            __m256 x_lo;
            __m256 x_hi;
            load16(x + i, (end - i < kLanes) ? end - i : kLanes, x_lo, x_hi);
            lo = _mm256_add_ps(lo, x_lo);
            hi = _mm256_add_ps(hi, x_hi);
        }
        total = total + fold(lo, hi);
    }
    return total;
}

float dot(const float* a, const float* b, std::size_t n, std::size_t block) noexcept {
    float total = 0.0F;
    for (std::size_t begin = 0; begin < n; begin += block) {
        const std::size_t end = (n - begin < block) ? n : begin + block;
        __m256 lo = _mm256_setzero_ps();
        __m256 hi = _mm256_setzero_ps();
        for (std::size_t i = begin; i < end; i += kLanes) {
            const std::size_t count = (end - i < kLanes) ? end - i : kLanes;
            __m256 a_lo;
            __m256 a_hi;
            __m256 b_lo;
            __m256 b_hi;
            load16(a + i, count, a_lo, a_hi);
            load16(b + i, count, b_lo, b_hi);
            lo = _mm256_add_ps(lo, _mm256_mul_ps(a_lo, b_lo));  // padding: 0 * 0 = +0
            hi = _mm256_add_ps(hi, _mm256_mul_ps(a_hi, b_hi));
        }
        total = total + fold(lo, hi);
    }
    return total;
}

void matmul_row8(const float* a_row, const float* b, std::size_t k, std::size_t n, std::size_t j, float* out,
                 std::size_t block) noexcept {
    // Register L holds canonical lane L of the eight dots for columns j..j+7.
    __m256 total = _mm256_setzero_ps();
    for (std::size_t begin = 0; begin < k; begin += block) {
        const std::size_t end = (k - begin < block) ? k : begin + block;
        __m256 lane[kLanes];
        for (auto& l : lane) {
            l = _mm256_setzero_ps();
        }
        for (std::size_t p = begin; p < end; ++p) {
            const __m256 prod = _mm256_mul_ps(_mm256_set1_ps(a_row[p]), _mm256_loadu_ps(b + (p * n) + j));
            __m256& acc = lane[(p - begin) % kLanes];
            acc = _mm256_add_ps(acc, prod);
        }
        for (std::size_t h = kLanes / 2; h >= 1; h /= 2) {
            for (std::size_t l = 0; l < h; ++l) {
                lane[l] = _mm256_add_ps(lane[l], lane[l + h]);
            }
        }
        total = _mm256_add_ps(total, lane[0]);
    }
    _mm256_storeu_ps(out, total);
}

void scale_gain(const float* in, float inv, const float* gain, float* out, std::size_t n) noexcept {
    const __m256 s = _mm256_set1_ps(inv);
    std::size_t c = 0;
    for (; c + 8 <= n; c += 8) {
        const __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(in + c), s);
        _mm256_storeu_ps(out + c, _mm256_mul_ps(scaled, _mm256_loadu_ps(gain + c)));
    }
    for (; c < n; ++c) {
        const float scaled = in[c] * inv;
        out[c] = scaled * gain[c];
    }
}

}  // namespace aios::nn::avx2::kernels
// NOLINTEND(portability-simd-intrinsics,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)

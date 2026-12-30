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

// math.hpp's constants, spelled the same so they round to the same floats.
constexpr float kLn2Hi = 0.693359375F;  // NOLINT(modernize-use-std-numbers): split constant, not ln 2
constexpr float kLn2Lo = -2.12194440054690583e-4F;
constexpr float kLog2e = 1.44269504088896341F;  // NOLINT(modernize-use-std-numbers): no <numbers> here
constexpr float kExpMaxArg = 88.72283172607421875F;
constexpr float kExpMinArg = -104.0F;

/// 2^e per lane for e in [-126, 127], from the exponent bits (math::detail::pow2).
__m256 pow2(__m256i e) noexcept {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(e, _mm256_set1_epi32(127)), 23));
}

/// math::exp on eight lanes: every branch is computed and the lane's branch selected afterwards.
__m256 exp8(__m256 x) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    // reduce_ln2: k = round_to_int(x * log2e), ties away from zero, then truncation like static_cast<int>.
    const __m256 t = _mm256_mul_ps(x, _mm256_set1_ps(kLog2e));
    const __m256 half = _mm256_set1_ps(0.5F);
    const __m256 rounded =
        _mm256_blendv_ps(_mm256_sub_ps(t, half), _mm256_add_ps(t, half), _mm256_cmp_ps(t, zero, _CMP_GE_OQ));
    const __m256i k = _mm256_cvttps_epi32(rounded);
    const __m256 kf = _mm256_cvtepi32_ps(k);
    const __m256 r = _mm256_sub_ps(_mm256_sub_ps(x, _mm256_mul_ps(kf, _mm256_set1_ps(kLn2Hi))),
                                   _mm256_mul_ps(kf, _mm256_set1_ps(kLn2Lo)));
    // expm1_poly, Horner order.
    __m256 p = _mm256_set1_ps(1.0F / 362880.0F);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0F / 40320.0F));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0F / 5040.0F));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0F / 720.0F));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0F / 120.0F));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0F / 24.0F));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0F / 6.0F));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), half);
    const __m256 q = _mm256_add_ps(r, _mm256_mul_ps(_mm256_mul_ps(r, r), p));
    const __m256 m = _mm256_add_ps(_mm256_set1_ps(1.0F), q);
    // scale(m, k): three ways, then pick per lane.
    const __m256 normal = _mm256_mul_ps(m, pow2(k));
    const __m256 big = _mm256_mul_ps(_mm256_mul_ps(m, pow2(_mm256_set1_epi32(127))),
                                     pow2(_mm256_sub_epi32(k, _mm256_set1_epi32(127))));
    const __m256 small =
        _mm256_mul_ps(_mm256_mul_ps(m, pow2(_mm256_add_epi32(k, _mm256_set1_epi32(64)))), pow2(_mm256_set1_epi32(-64)));
    __m256 y = _mm256_blendv_ps(normal, big, _mm256_castsi256_ps(_mm256_cmpgt_epi32(k, _mm256_set1_epi32(127))));
    y = _mm256_blendv_ps(y, small, _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(-126), k)));
    // The early returns of math::exp, in the opposite order so the first one wins.
    y = _mm256_blendv_ps(y, zero, _mm256_cmp_ps(x, _mm256_set1_ps(kExpMinArg), _CMP_LT_OQ));
    y = _mm256_blendv_ps(y, _mm256_set1_ps(__builtin_inff()), _mm256_cmp_ps(x, _mm256_set1_ps(kExpMaxArg), _CMP_GT_OQ));
    return _mm256_blendv_ps(y, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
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

void axpy(float x, const float* w, float* acc, std::size_t n) noexcept {
    const __m256 s = _mm256_set1_ps(x);
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const __m256 prod = _mm256_mul_ps(s, _mm256_loadu_ps(w + j));
        _mm256_storeu_ps(acc + j, _mm256_add_ps(_mm256_loadu_ps(acc + j), prod));
    }
    for (; j < n; ++j) {
        const float prod = x * w[j];
        acc[j] = acc[j] + prod;
    }
}

void add_into(float* dst, const float* src, std::size_t n) noexcept {
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_loadu_ps(src + j)));
    }
    for (; j < n; ++j) {
        dst[j] = dst[j] + src[j];
    }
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

void exp(const float* x, float* out, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, exp8(_mm256_loadu_ps(x + i)));
    }
    if (i < n) {
        alignas(32) float buf[8] = {};
        for (std::size_t c = 0; i + c < n; ++c) {
            buf[c] = x[i + c];
        }
        _mm256_store_ps(buf, exp8(_mm256_load_ps(buf)));
        for (std::size_t c = 0; i + c < n; ++c) {
            out[i + c] = buf[c];
        }
    }
}

void dequantize_q8(const std::int8_t* q, const float* scales, std::size_t blocks, float* out) noexcept {
    for (std::size_t b = 0; b < blocks; ++b) {
        const __m256 d = _mm256_set1_ps(scales[b]);
        for (std::size_t j = 0; j < 32; j += 8) {
            const std::size_t at = (b * 32) + j;
            // Eight int8 -> int32 -> float (exact), then one multiply: the scalar d * float(q).
            const __m128i bytes = _mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(q + at));  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
            const __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            _mm256_storeu_ps(out + at, _mm256_mul_ps(d, v));
        }
    }
}

void dequantize_q4(const std::uint8_t* qs, const float* scales, std::size_t blocks, float* out) noexcept {
    const __m128i low_nibble = _mm_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi32(8);
    for (std::size_t b = 0; b < blocks; ++b) {
        const __m256 d = _mm256_set1_ps(scales[b]);
        const __m128i bytes = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(qs + (b * 16)));  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
        const __m128i lo = _mm_and_si128(bytes, low_nibble);   // elements 0..15
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), low_nibble);  // elements 16..31
        const __m128i parts[4] = {lo, _mm_srli_si128(lo, 8), hi, _mm_srli_si128(hi, 8)};
        for (std::size_t p = 0; p < 4; ++p) {
            // Eight codes -> int32 - 8 -> float (exact), then one multiply: the scalar float(q - 8) * d.
            const __m256i q = _mm256_sub_epi32(_mm256_cvtepu8_epi32(parts[p]), eight);
            _mm256_storeu_ps(out + (b * 32) + (p * 8), _mm256_mul_ps(_mm256_cvtepi32_ps(q), d));
        }
    }
}

}  // namespace aios::nn::avx2::kernels
// NOLINTEND(portability-simd-intrinsics,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)

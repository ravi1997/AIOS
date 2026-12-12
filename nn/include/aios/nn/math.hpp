#pragma once

#include <bit>
#include <cstdint>
#include <limits>

/// In-house transcendentals (roadmap M5.3). Built only from IEEE-754 float +, -, *, / and bit operations,
/// evaluated in the exact order written here, so every compiler and every backend gets the same bits
/// (no libm, whose results vary across platforms and versions). Accelerated backends must replicate these
/// sequences operation for operation. Error bounds against the exact value, checked in math_test.cpp:
///   exp, log: <= 1 ulp; expm1: <= 2 ulp; tanh, sigmoid: <= 3 ulp (measured worst: 0.95, 0.83, 1.4, 2.4, 2.3).
namespace aios::nn::math {

namespace detail {

inline constexpr float kInf = std::numeric_limits<float>::infinity();
inline constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
inline constexpr float kLn2Hi = 0.693359375F;              // 0x3f318000: few mantissa bits, so k * kLn2Hi is exact
inline constexpr float kLn2Lo = -2.12194440054690583e-4F;  // ln 2 - kLn2Hi
inline constexpr float kLog2e = 1.44269504088896341F;
/// Largest float whose e^x is finite (0x42b17217); e^x overflows for every x above it.
inline constexpr float kExpMaxArg = 88.72283172607421875F;

[[nodiscard]] constexpr bool is_nan(float x) noexcept {
    return x != x;
}

/// 2^k for k in [-126, 127], built from the exponent bits.
[[nodiscard]] constexpr float pow2(int k) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(k + 127) << 23U);
}

/// p * 2^k for any k the reductions produce, with correct overflow to infinity and a gradual underflow.
[[nodiscard]] constexpr float scale(float p, int k) noexcept {
    if (k > 127) return (p * pow2(127)) * pow2(k - 127);
    if (k < -126) return (p * pow2(k + 64)) * pow2(-64);
    return p * pow2(k);
}

/// Nearest integer to t, ties away from zero; |t| is small enough to fit an int.
[[nodiscard]] constexpr int round_to_int(float t) noexcept {
    return static_cast<int>(t >= 0.0F ? t + 0.5F : t - 0.5F);
}

/// Cody-Waite reduction: x = k ln2 + r with |r| <= ln2 / 2 (plus rounding).
struct Reduced {
    int k;
    float r;
};
[[nodiscard]] constexpr Reduced reduce_ln2(float x) noexcept {
    const int k = round_to_int(x * kLog2e);
    const auto kf = static_cast<float>(k);
    return {k, (x - (kf * kLn2Hi)) - (kf * kLn2Lo)};
}

/// e^r - 1 for |r| <= 0.35 by its Taylor series to r^9 / 9!, Horner order.
[[nodiscard]] constexpr float expm1_poly(float r) noexcept {
    float p = 1.0F / 362880.0F;
    p = (p * r) + (1.0F / 40320.0F);
    p = (p * r) + (1.0F / 5040.0F);
    p = (p * r) + (1.0F / 720.0F);
    p = (p * r) + (1.0F / 120.0F);
    p = (p * r) + (1.0F / 24.0F);
    p = (p * r) + (1.0F / 6.0F);
    p = (p * r) + 0.5F;
    return r + ((r * r) * p);
}

[[nodiscard]] constexpr float with_sign_of(float magnitude, float sign_source) noexcept {
    const std::uint32_t sign = std::bit_cast<std::uint32_t>(sign_source) & 0x80000000U;
    return std::bit_cast<float>((std::bit_cast<std::uint32_t>(magnitude) & 0x7fffffffU) | sign);
}

}  // namespace detail

/// e^x.
[[nodiscard]] constexpr float exp(float x) noexcept {
    if (detail::is_nan(x)) return x;
    if (x > detail::kExpMaxArg) return detail::kInf;  // never let a multiply overflow (not constant)
    if (x < -104.0F) return 0.0F;
    const auto [k, r] = detail::reduce_ln2(x);
    return detail::scale(1.0F + detail::expm1_poly(r), k);
}

/// e^x - 1, accurate near zero.
[[nodiscard]] constexpr float expm1(float x) noexcept {
    if (detail::is_nan(x)) return x;
    if (x == 0.0F) return x;  // keeps the sign of -0
    if (x > detail::kExpMaxArg) return detail::kInf;
    if (x < -18.0F) return -1.0F;  // e^-18 is below half an ulp of 1
    const auto [k, r] = detail::reduce_ln2(x);
    const float q = detail::expm1_poly(r);
    if (k == 0) return q;
    if (k > 24) return detail::scale(q + 1.0F, k) - 1.0F;
    const float two_k = detail::pow2(k);
    return (two_k * q) + (two_k - 1.0F);  // 2^k - 1 is exact here
}

/// Natural logarithm. log(0) = -inf, log(negative) = NaN.
[[nodiscard]] constexpr float log(float x) noexcept {
    if (detail::is_nan(x) || x < 0.0F) return detail::kNaN;
    if (x == 0.0F) return -detail::kInf;
    if (x == detail::kInf) return x;
    int e = 0;
    std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
    if (bits < 0x00800000U) {  // subnormal: scale into the normal range exactly
        bits = std::bit_cast<std::uint32_t>(x * detail::pow2(25));
        e = -25;
    }
    e += static_cast<int>(bits >> 23U) - 127;
    float m = std::bit_cast<float>((bits & 0x007fffffU) | 0x3f800000U);  // [1, 2)
    if (m > 1.41421356F) {
        m = m * 0.5F;
        e += 1;
    }
    const float f = m - 1.0F;  // exact
    const float s = f / (2.0F + f);
    const float z = s * s;
    float r = 2.0F / 11.0F;
    r = (r * z) + (2.0F / 9.0F);
    r = (r * z) + (2.0F / 7.0F);
    r = (r * z) + (2.0F / 5.0F);
    r = (r * z) + (2.0F / 3.0F);
    r = r * z;
    const float hfsq = 0.5F * (f * f);
    const auto ef = static_cast<float>(e);
    // log(1 + f) = f - hfsq + s * (hfsq + R), arranged so the division's error only touches small terms.
    return (ef * detail::kLn2Hi) + (f - (hfsq - ((s * (hfsq + r)) + (ef * detail::kLn2Lo))));
}

/// Hyperbolic tangent, odd and saturating at +-1.
[[nodiscard]] constexpr float tanh(float x) noexcept {
    if (detail::is_nan(x)) return x;
    const float a = detail::with_sign_of(x, 1.0F);
    if (a > 9.1F) return detail::with_sign_of(1.0F, x);
    const float e = expm1(a + a);
    // Small |x|: e / (e + 2) keeps relative accuracy. From tanh = 1/2 on, 1 - 2 / (e + 2) keeps the
    // quotient small, so the result rises monotonically into the saturation at 1.
    if (a < 0.5493061443F) return detail::with_sign_of(e / (e + 2.0F), x);  // atanh(1/2)
    return detail::with_sign_of(1.0F - (2.0F / (e + 2.0F)), x);
}

/// Logistic function 1 / (1 + e^-x), evaluated on the side that does not lose precision.
[[nodiscard]] constexpr float sigmoid(float x) noexcept {
    if (detail::is_nan(x)) return x;
    if (x >= 0.0F) return 1.0F / (1.0F + exp(-x));
    const float e = exp(x);
    return e / (1.0F + e);
}

}  // namespace aios::nn::math

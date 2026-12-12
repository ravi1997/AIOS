#include "aios/nn/math.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include <doctest/doctest.h>

namespace nm = aios::nn::math;

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

/// Distance in units in the last place between a float result and the exact value (from double libm).
/// Non-finite results are only accepted where the exact value rounds to the same infinity.
double ulp_error(float got, double exact) {
    constexpr double kReject = 1e9;
    const auto rounded = static_cast<float>(exact);
    if (std::isinf(rounded)) return got == rounded ? 0.0 : kReject;
    if (!std::isfinite(got)) return kReject;
    const float mag = std::fabs(rounded);
    // Spacing above |rounded|, except at the largest finite float where only the spacing below exists.
    const double ulp = mag == std::numeric_limits<float>::max()
                           ? static_cast<double>(mag) - static_cast<double>(std::nextafter(mag, 0.0F))
                           : static_cast<double>(std::nextafter(mag, kInf)) - static_cast<double>(mag);
    return std::fabs(static_cast<double>(got) - exact) / ulp;
}

template <typename F, typename R>
double max_ulp(F f, R reference, float lo, float hi, int steps) {
    double worst = 0.0;
    for (int i = 0; i <= steps; ++i) {
        const float x = lo + ((hi - lo) * static_cast<float>(i) / static_cast<float>(steps));
        const double e = ulp_error(f(x), reference(static_cast<double>(x)));
        if (e > worst) worst = e;
    }
    return worst;
}

}  // namespace

TEST_CASE("exp special values") {
    CHECK(nm::exp(0.0F) == 1.0F);
    CHECK(nm::exp(-kInf) == 0.0F);
    CHECK(nm::exp(kInf) == kInf);
    CHECK(std::isnan(nm::exp(std::numeric_limits<float>::quiet_NaN())));
    CHECK(nm::exp(89.0F) == kInf);
    CHECK(nm::exp(-104.0F) == 0.0F);
    CHECK(nm::exp(1.0F) == doctest::Approx(2.718281828).epsilon(1e-7));
}

TEST_CASE("exp error stays within 1 ulp, subnormal outputs included") {
    CHECK(max_ulp(nm::exp, [](double x) { return std::exp(x); }, -87.0F, 88.5F, 200000) <= 1.0);
    CHECK(max_ulp(nm::exp, [](double x) { return std::exp(x); }, -1.0F, 1.0F, 100000) <= 1.0);
    // Subnormal results: one ulp is one subnormal step, 2^-149.
    for (float x = -104.0F; x < -87.0F; x += 0.01F) {
        const double err = std::fabs(static_cast<double>(nm::exp(x)) - std::exp(static_cast<double>(x)));
        CHECK(err <= 0x1p-149);
    }
}

TEST_CASE("expm1 keeps relative accuracy near zero") {
    CHECK(nm::expm1(0.0F) == 0.0F);
    CHECK(std::signbit(nm::expm1(-0.0F)));
    CHECK_FALSE(std::signbit(nm::expm1(0.0F)));
    CHECK(max_ulp(nm::expm1, [](double x) { return std::expm1(x); }, -1e-3F, 1e-3F, 20000) <= 2.0);
    CHECK(max_ulp(nm::expm1, [](double x) { return std::expm1(x); }, -17.0F, 20.0F, 100000) <= 2.0);
    CHECK(nm::expm1(-kInf) == -1.0F);
}

TEST_CASE("log special values") {
    CHECK(nm::log(1.0F) == 0.0F);
    CHECK(nm::log(0.0F) == -kInf);
    CHECK(nm::log(kInf) == kInf);
    CHECK(std::isnan(nm::log(-1.0F)));
    CHECK(std::isnan(nm::log(std::numeric_limits<float>::quiet_NaN())));
}

TEST_CASE("log error stays within 1 ulp, subnormal inputs included") {
    CHECK(max_ulp(nm::log, [](double x) { return std::log(x); }, 0.5F, 2.0F, 200000) <= 1.0);
    CHECK(max_ulp(nm::log, [](double x) { return std::log(x); }, 1e-30F, 1e30F, 200000) <= 1.0);
    CHECK(max_ulp(nm::log, [](double x) { return std::log(x); }, 1e-44F, 1e-38F, 20000) <= 1.0);
}

TEST_CASE("tanh is odd, saturates, and stays within 3 ulp") {
    CHECK(nm::tanh(0.0F) == 0.0F);
    CHECK(nm::tanh(20.0F) == 1.0F);
    CHECK(nm::tanh(-20.0F) == -1.0F);
    CHECK(nm::tanh(kInf) == 1.0F);
    for (float x = 0.0F; x < 10.0F; x += 0.0137F) CHECK(nm::tanh(-x) == -nm::tanh(x));
    CHECK(max_ulp(nm::tanh, [](double x) { return std::tanh(x); }, -10.0F, 10.0F, 200000) <= 3.0);
    CHECK(max_ulp(nm::tanh, [](double x) { return std::tanh(x); }, -1e-3F, 1e-3F, 20000) <= 3.0);
}

TEST_CASE("tanh rises monotonically into saturation") {
    float prev = nm::tanh(0.0F);
    for (auto bits = std::bit_cast<std::uint32_t>(0.25F); bits <= std::bit_cast<std::uint32_t>(9.5F); bits += 7U) {
        const float y = nm::tanh(std::bit_cast<float>(bits));
        REQUIRE(y >= prev);
        prev = y;
    }
    CHECK(prev == 1.0F);
}

TEST_CASE("ulp_error rejects unexpected non-finite results and handles the largest float") {
    CHECK(ulp_error(std::numeric_limits<float>::quiet_NaN(), 1.0) > 1e6);
    CHECK(ulp_error(kInf, 1.0) > 1e6);
    const float max = std::numeric_limits<float>::max();
    CHECK(ulp_error(std::nextafter(max, 0.0F), static_cast<double>(max)) == 1.0);
}

TEST_CASE("sigmoid is bounded and stays within 3 ulp") {
    CHECK(nm::sigmoid(0.0F) == 0.5F);
    CHECK(nm::sigmoid(kInf) == 1.0F);
    CHECK(nm::sigmoid(-kInf) == 0.0F);
    const auto exact = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    CHECK(max_ulp(nm::sigmoid, exact, -80.0F, 30.0F, 200000) <= 3.0);
}

TEST_CASE("math functions are usable in constant expressions") {
    static_assert(nm::exp(0.0F) == 1.0F);
    static_assert(nm::log(1.0F) == 0.0F);
    static_assert(nm::sigmoid(0.0F) == 0.5F);
    static_assert(nm::exp(89.0F) == kInf);
    static_assert(nm::expm1(89.0F) == kInf);
    static_assert(nm::exp(88.72283172607421875F) < kInf);
    static_assert(nm::expm1(88.72283172607421875F) < kInf);
}

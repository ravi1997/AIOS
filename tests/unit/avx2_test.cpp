#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/attention.hpp"
#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/math.hpp"
#include "aios/nn/q4.hpp"
#include "aios/nn/q8.hpp"
#include "aios/nn/reduce.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/rng.hpp"
#include "aios/nn/tensor.hpp"

using namespace aios::nn;

namespace {

std::vector<float> adversarial(std::size_t n, std::uint64_t seed) {
    std::vector<float> v(n);
    std::uint64_t s = seed;
    for (float& x : v) {
        s = (s * 6364136223846793005ULL) + 1442695040888963407ULL;
        const auto mant = static_cast<float>((s >> 40U) & 0xFFFFU) / 65536.0F;
        const auto exp = static_cast<int>((s >> 33U) % 40U) - 20;
        const float sign = ((s >> 63U) != 0U) ? -1.0F : 1.0F;
        x = sign * (1.0F + mant) * std::bit_cast<float>(static_cast<std::uint32_t>(127 + exp) << 23U);
    }
    return v;
}

Tensor random_tensor(Shape shape, std::uint64_t seed) {
    return *Tensor::from(shape, adversarial(shape.numel(), seed));
}

/// Values in [-2, 2): realistic activations, so softmax weights are neither all 0 nor all NaN.
Tensor moderate_tensor(Shape shape, std::uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor t(shape);
    for (float& x : t.data()) {
        x = (rng.uniform() * 4.0F) - 2.0F;
    }
    return t;
}

std::uint32_t bits(float f) {
    return std::bit_cast<std::uint32_t>(f);
}

}  // namespace

TEST_CASE("AVX2 sum and dot match the scalar reference bit for bit") {
    if (!avx2::available()) {
        MESSAGE("AVX2 not available on this CPU; skipping");
        return;
    }
    for (const std::size_t n : {0UZ, 1UZ, 7UZ, 8UZ, 15UZ, 16UZ, 17UZ, 33UZ, 1000UZ, kReduceBlock - 1, kReduceBlock,
                                kReduceBlock + 5, (3 * kReduceBlock) + 31}) {
        CAPTURE(n);
        const auto a = adversarial(n, 3 + n);
        const auto b = adversarial(n, 1000 + n);
        CHECK(bits(avx2::sum(a)) == bits(ref::sum(a)));
        CHECK(bits(avx2::dot(a, b)) == bits(ref::dot(a, b)));
    }
}

TEST_CASE("AVX2 matmul matches the scalar reference bit for bit") {
    if (!avx2::available()) {
        MESSAGE("AVX2 not available on this CPU; skipping");
        return;
    }
    const std::size_t dims[][3] = {{1, 1, 1},   {3, 5, 7},    {4, 16, 8},   {5, 17, 9},
                                   {2, 33, 24}, {7, 100, 31}, {2, 4200, 10}};
    for (const auto& d : dims) {
        CAPTURE(d[0]);
        CAPTURE(d[1]);
        CAPTURE(d[2]);
        const Tensor a = random_tensor(Shape{d[0], d[1]}, d[0] + d[1]);
        const Tensor b = random_tensor(Shape{d[1], d[2]}, d[1] + d[2] + 99);
        const auto fast = avx2::matmul(a, b);
        REQUIRE(fast.has_value());
        CHECK(bit_equal(*fast, *ref::matmul(a, b)));
    }
    CHECK(avx2::matmul(Tensor(Shape{2, 3}), Tensor(Shape{2, 3})).error() == TensorError::ShapeMismatch);
}

TEST_CASE("AVX2 keeps NaN and infinity behaviour of the reference") {
    if (!avx2::available()) return;
    std::vector<float> v(40, 1.0F);
    v[3] = std::numeric_limits<float>::infinity();
    CHECK(bits(avx2::sum(v)) == bits(ref::sum(v)));
    v[20] = -std::numeric_limits<float>::infinity();
    CHECK(bits(avx2::sum(v)) == bits(ref::sum(v)));
}

TEST_CASE("every NaN a reduction produces is the canonical quiet NaN, in both backends") {
    const auto nan_with = [](std::uint32_t payload) { return std::bit_cast<float>(payload); };
    const std::uint32_t canonical = std::bit_cast<std::uint32_t>(kCanonicalNaN);
    CHECK(canonical == 0x7fc00000U);
    const std::vector<float> a{nan_with(0x7fc00001U)};
    const std::vector<float> b{nan_with(0x7fc00002U)};
    CHECK(bits(ref::dot(a, b)) == canonical);
    CHECK(bits(avx2::dot(a, b)) == canonical);
    std::vector<float> v(40, 1.0F);
    v[3] = nan_with(0xffc00005U);  // negative NaN with a payload
    v[21] = nan_with(0x7fc00009U);
    CHECK(bits(ref::sum(v)) == canonical);
    CHECK(bits(avx2::sum(v)) == canonical);
    v[3] = std::numeric_limits<float>::infinity();
    v[21] = -std::numeric_limits<float>::infinity();  // inf - inf
    CHECK(bits(ref::sum(v)) == canonical);
    CHECK(bits(avx2::sum(v)) == canonical);

    Tensor x(Shape{2, 3});
    Tensor y(Shape{3, 9});  // 9 columns: one 8-wide AVX2 block and one scalar tail column
    x.at(0, 1) = nan_with(0x7fc00001U);
    y.at(1, 0) = nan_with(0x7fc00002U);
    y.at(1, 8) = nan_with(0xffc00003U);
    const Tensor r = *ref::matmul(x, y);
    const Tensor s = *avx2::matmul(x, y);
    CHECK(bit_equal(r, s));
    CHECK(bits(r.at(0, 0)) == canonical);
    CHECK(bits(s.at(0, 8)) == canonical);
}

TEST_CASE("AVX2 matmul with an empty inner dimension gives zeros") {
    const Tensor a(Shape{3, 0});
    const Tensor b(Shape{0, 10});
    const auto c = avx2::matmul(a, b);
    REQUIRE(c.has_value());
    CHECK(c->shape() == Shape{3, 10});
    for (const float v : c->data()) {
        CHECK(bits(v) == 0U);
    }
}

TEST_CASE("matmul_kernel_calls counts only matmuls that ran the AVX2 row kernel (M5.101)") {
    const auto counted = [](const Tensor& a, const Tensor& b) {
        const std::uint64_t before = avx2::matmul_kernel_calls();
        (void)avx2::matmul(a, b);
        return avx2::matmul_kernel_calls() - before;
    };
    // Never counted: under 8 output columns, an empty product or inner dimension, bad shapes.
    CHECK(counted(Tensor(Shape{1, 1}), Tensor(Shape{1, 1})) == 0);
    CHECK(counted(Tensor(Shape{2, 4}), Tensor(Shape{4, 7})) == 0);
    CHECK(counted(Tensor(Shape{0, 4}), Tensor(Shape{4, 16})) == 0);
    CHECK(counted(Tensor(Shape{3, 0}), Tensor(Shape{0, 10})) == 0);
    CHECK(counted(Tensor(Shape{2, 4}), Tensor(Shape{5, 16})) == 0);
    CHECK(counted(Tensor(Shape{4}), Tensor(Shape{4, 16})) == 0);
    {
        const avx2::ForceReference force;
        CHECK(counted(Tensor(Shape{2, 4}), Tensor(Shape{4, 16})) == 0);
    }
    // Counted once per call when the kernel exists and is not forced off: 8 or more columns.
    const std::uint64_t wide = counted(Tensor(Shape{2, 4}), Tensor(Shape{4, 8}));
    CHECK(wide == (avx2::available() ? 1U : 0U));
    CHECK(counted(Tensor(Shape{3, 5}), Tensor(Shape{5, 24})) == wide);
}

TEST_CASE("AVX2 RMSNorm and causal attention match the scalar reference bit for bit") {
    // Without AVX2 these fall back to the reference, so the checks hold on every CPU.
    const std::array<std::array<std::size_t, 3>, 7> dims{
        {{1, 1, 1}, {1, 8, 8}, {3, 5, 7}, {6, 16, 9}, {9, 17, 24}, {17, 33, 31}, {40, 64, 64}}};
    for (const auto& d : dims) {
        const std::size_t t = d[0];
        const std::size_t w = d[1];
        const std::size_t dv = d[2];
        CAPTURE(t);
        CAPTURE(w);
        CAPTURE(dv);
        for (const bool wild : {false, true}) {
            CAPTURE(wild);
            const auto make = [&](Shape s, std::uint64_t seed) {
                return wild ? random_tensor(s, seed) : moderate_tensor(s, seed);
            };
            const Tensor x = make(Shape{t, w}, t + w);
            const Tensor gain = make(Shape{w}, w + 5);
            CHECK(bit_equal(avx2::rms_norm_rows(x, gain, 1e-5F), ref::rms_norm_rows(x, gain, 1e-5F)));
            const Tensor q = make(Shape{t, w}, t + 11);
            const Tensor k = make(Shape{t, w}, t + 12);
            const Tensor v = make(Shape{t, dv}, t + 13);
            CHECK(bit_equal(avx2::causal_attention(q, k, v), ref::causal_attention(q, k, v)));
        }
    }
}

TEST_CASE("AVX2 attention keeps the reference's NaN rules and refuses the same shapes") {
    Tensor q = moderate_tensor(Shape{4, 8}, 1);
    const Tensor k = moderate_tensor(Shape{4, 8}, 2);
    Tensor v = moderate_tensor(Shape{4, 9}, 3);
    v.at(3, 0) = std::numeric_limits<float>::quiet_NaN();  // a later value never reaches earlier rows
    v.at(3, 8) = std::numeric_limits<float>::infinity();
    q.at(2, 1) = std::numeric_limits<float>::infinity();
    const Tensor r = ref::causal_attention(q, k, v);
    const Tensor s = avx2::causal_attention(q, k, v);
    CHECK(bit_equal(r, s));
    CHECK(bits(s.at(0, 0)) == bits(r.at(0, 0)));

    CHECK_THROWS_AS((void)avx2::causal_attention(Tensor(Shape{2, 3}), Tensor(Shape{3, 3}), Tensor(Shape{2, 3})),
                    std::invalid_argument);
    CHECK_THROWS_AS((void)avx2::causal_attention(Tensor(Shape{2, 0}), Tensor(Shape{2, 0}), Tensor(Shape{2, 3})),
                    std::invalid_argument);
    CHECK_THROWS_AS((void)avx2::rms_norm_rows(Tensor(Shape{2, 3}), Tensor(Shape{4}), 1e-5F), std::invalid_argument);
    CHECK_THROWS_AS((void)avx2::rms_norm_rows(Tensor(Shape{6}), Tensor(Shape{6}), 1e-5F), std::invalid_argument);
}

TEST_CASE("AVX2 exp matches math::exp bit for bit") {
    // Edge cases: NaN payloads pass through, the overflow and underflow cut-offs, subnormal results,
    // signed zeros and the scale() branches at k = 128 and k < -126.
    std::vector<float> x{0.0F,
                         -0.0F,
                         1.0F,
                         -1.0F,
                         0.5F,
                         -0.5F,
                         88.72283172607421875F,
                         std::nextafter(88.72283172607421875F, 100.0F),
                         88.5F,
                         -87.0F,
                         -88.0F,
                         -100.0F,
                         -103.97F,
                         -104.0F,
                         std::nextafter(-104.0F, -200.0F),
                         -1e30F,
                         1e30F,
                         std::numeric_limits<float>::infinity(),
                         -std::numeric_limits<float>::infinity(),
                         std::numeric_limits<float>::denorm_min(),
                         std::bit_cast<float>(0x7fc00001U),
                         std::bit_cast<float>(0xffc12345U),
                         std::bit_cast<float>(0x7f800001U)};
    // A sweep over every 9973rd bit pattern: all signs, exponents and NaN encodings.
    for (std::uint64_t b = 0; b <= 0xffffffffULL; b += 9973) {
        x.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(b)));
    }
    std::vector<float> y(x.size());
    for (const std::size_t n : {x.size(), 1UZ, 7UZ, 8UZ, 9UZ}) {  // full blocks and padded tails
        CAPTURE(n);
        avx2::exp(std::span<const float>(x).first(n), std::span<float>(y).first(n));
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (bits(y[i]) != bits(math::exp(x[i]))) {
                ++mismatches;
                CAPTURE(x[i]);
                CHECK(bits(y[i]) == bits(math::exp(x[i])));
            }
        }
        CHECK(mismatches == 0);
    }
    CHECK_THROWS_AS(avx2::exp(std::span<const float>(x).first(3), std::span<float>(y).first(2)), std::invalid_argument);
}

TEST_CASE("AVX2 softmax matches the reference bit for bit, masked rows included") {
    for (const std::size_t cols : {1UZ, 5UZ, 8UZ, 13UZ, 64UZ}) {
        CAPTURE(cols);
        Tensor x = moderate_tensor(Shape{4, cols}, cols);
        x.at(1, 0) = -std::numeric_limits<float>::infinity();
        for (std::size_t c = 0; c < cols; ++c) {
            x.at(2, c) = -std::numeric_limits<float>::infinity();  // fully masked row stays zeros
        }
        x.at(3, cols - 1) = std::numeric_limits<float>::quiet_NaN();
        CHECK(bit_equal(avx2::softmax_rows(x), ref::softmax_rows(x)));
        const Tensor wild = random_tensor(Shape{3, cols}, cols + 1);
        CHECK(bit_equal(avx2::softmax_rows(wild), ref::softmax_rows(wild)));
    }
    CHECK_THROWS_AS((void)avx2::softmax_rows(Tensor(Shape{6})), std::invalid_argument);
}

TEST_CASE("AVX2 q8_matmul matches the reference bit for bit") {
    for (const std::size_t m : {1UZ, 3UZ, 7UZ}) {
        for (const std::size_t k : {32UZ, 64UZ, 96UZ}) {
            for (const std::size_t n : {1UZ, 5UZ, 40UZ}) {
                CAPTURE(m);
                CAPTURE(k);
                CAPTURE(n);
                const Q8Matrix w = quantize_q8_0(moderate_tensor(Shape{n, k}, (k * n) + 1));
                Tensor x = moderate_tensor(Shape{m, k}, m + k + n);
                const auto fast = avx2::q8_matmul(x, w);
                REQUIRE(fast.has_value());
                CHECK(bit_equal(*fast, *q8_matmul(x, w)));  // NOLINT(bugprone-unchecked-optional-access)
                x.at(m - 1, k - 1) = std::numeric_limits<float>::quiet_NaN();
                CHECK(
                    bit_equal(*avx2::q8_matmul(x, w), *q8_matmul(x, w)));  // NOLINT(bugprone-unchecked-optional-access)
            }
        }
    }
    const Q8Matrix w = quantize_q8_0(moderate_tensor(Shape{4, 32}, 9));
    CHECK(avx2::q8_matmul(Tensor(Shape{2, 64}), w).error() == TensorError::ShapeMismatch);
    CHECK(avx2::q8_matmul(Tensor(Shape{64}), w).error() == TensorError::RankMismatch);
    Q8Matrix broken = w;
    broken.values.pop_back();
    CHECK(avx2::q8_matmul(Tensor(Shape{2, 32}), broken).error() == TensorError::ShapeMismatch);
}

TEST_CASE("AVX2 q4_matmul matches the reference bit for bit (M5.30c)") {
    for (const std::size_t m : {1UZ, 3UZ, 7UZ}) {
        for (const std::size_t k : {32UZ, 64UZ, 96UZ}) {
            for (const std::size_t n : {1UZ, 5UZ, 40UZ}) {
                CAPTURE(m);
                CAPTURE(k);
                CAPTURE(n);
                const Q4Matrix w = quantize_q4_0(moderate_tensor(Shape{n, k}, (k * n) + 3));
                Tensor x = moderate_tensor(Shape{m, k}, m + k + n + 1);
                const auto fast = avx2::q4_matmul(x, w);
                REQUIRE(fast.has_value());
                CHECK(bit_equal(*fast, *q4_matmul(x, w)));  // NOLINT(bugprone-unchecked-optional-access)
                x.at(m - 1, k - 1) = std::numeric_limits<float>::quiet_NaN();
                CHECK(
                    bit_equal(*avx2::q4_matmul(x, w), *q4_matmul(x, w)));  // NOLINT(bugprone-unchecked-optional-access)
            }
        }
    }
    const Q4Matrix w = quantize_q4_0(moderate_tensor(Shape{4, 32}, 9));
    CHECK(avx2::q4_matmul(Tensor(Shape{2, 64}), w).error() == TensorError::ShapeMismatch);
    CHECK(avx2::q4_matmul(Tensor(Shape{64}), w).error() == TensorError::RankMismatch);
    Q4Matrix broken = w;
    broken.quants.pop_back();
    CHECK(avx2::q4_matmul(Tensor(Shape{2, 32}), broken).error() == TensorError::ShapeMismatch);
}

TEST_CASE("avx2::sparse_matmul equals matmul bit for bit and counts as a kernel call (M5.126)") {
    struct Case {
        std::size_t m, k, n;
    };
    SplitMix64 rng(126);
    // n = 24 and 16 are the hosted hidden widths; 7, 9 and 17 leave scalar tails; k = 5000 crosses a block.
    for (const Case c :
         {Case{1, 128, 24}, Case{1, 201, 16}, Case{3, 37, 7}, Case{2, 5000, 9}, Case{4, 64, 17}, Case{1, 3, 8}}) {
        CAPTURE(c.n);
        Tensor a(Shape{c.m, c.k});
        Tensor b(Shape{c.k, c.n});
        for (float& v : a.data()) {
            const float u = rng.uniform();
            v = u < 0.83F ? (u < 0.41F ? -0.0F : 0.0F) : ((u * 2e3F) - 1.8e3F);
        }
        for (float& v : b.data()) {
            v = (rng.uniform() * 2.0F) - 1.0F;
        }
        b.data()[0] = 1e30F;
        a.data()[1] = std::numeric_limits<float>::quiet_NaN();  // a kept term, canonicalised
        const std::uint64_t before = avx2::matmul_kernel_calls();
        const auto sparse = avx2::sparse_matmul(a, b);
        const std::uint64_t ran = avx2::matmul_kernel_calls() - before;
        REQUIRE(sparse.has_value());
        CHECK(bit_equal(*sparse, *ref::matmul(a, b)));
        CHECK(ran == (avx2::available() && c.n >= 8 ? 1U : 0U));
    }
    // Empty shapes and shape errors behave as ref::sparse_matmul, and never count.
    const std::uint64_t before = avx2::matmul_kernel_calls();
    const auto one = *Tensor::from(Shape{1, 1}, {1.0F});
    CHECK(bit_equal(*avx2::sparse_matmul(one, Tensor(Shape{1, 0})), Tensor(Shape{1, 0})));
    CHECK(bit_equal(*avx2::sparse_matmul(Tensor(Shape{0, 4}), Tensor(Shape{4, 16})), Tensor(Shape{0, 16})));
    CHECK(bit_equal(*avx2::sparse_matmul(Tensor(Shape{2, 4}), Tensor(Shape{4, 16})), Tensor(Shape{2, 16})));
    CHECK(avx2::sparse_matmul(Tensor(Shape{2, 4}), Tensor(Shape{5, 16})).error() == TensorError::ShapeMismatch);
    CHECK(avx2::sparse_matmul(Tensor(Shape{4}), Tensor(Shape{4, 16})).error() == TensorError::RankMismatch);
    CHECK(avx2::matmul_kernel_calls() == before);
}

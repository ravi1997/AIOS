// M5.60: the freestanding Q8_0 matvec is the hosted Q8_0 path, bit for bit (M5.82: more shapes and scales).
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/freestanding/q8.hpp"
#include "aios/nn/gguf.hpp"
#include "aios/nn/q8.hpp"
#include "aios/nn/rng.hpp"
#include "aios/nn/tensor.hpp"

namespace fs = aios::nn::fs;
using aios::nn::Q8Matrix;
using aios::nn::Shape;
using aios::nn::Tensor;

namespace {

/// Random Q8_0 weights: f16 scales of either sign with exponents around 2^-6, int8 values in [-128, 127].
Q8Matrix random_q8(std::size_t rows, std::size_t cols, std::uint64_t seed) {
    aios::nn::SplitMix64 rng(seed);
    Q8Matrix w{.rows = rows, .cols = cols, .scales = {}, .values = {}};
    for (std::size_t b = 0; b < rows * cols / aios::nn::kQ8Block; ++b) {
        const auto r = rng.next();
        w.scales.push_back(static_cast<std::uint16_t>(((r & 1U) << 15U) | (((3U + ((r >> 1U) % 10U)) & 0x1FU) << 10U) |
                                                      ((r >> 8U) & 0x3FFU)));
    }
    for (std::size_t i = 0; i < rows * cols; ++i) {
        w.values.push_back(static_cast<std::int8_t>(static_cast<std::uint8_t>(rng.next() & 0xFFU)));
    }
    return w;
}

fs::Q8Ref ref_of(const Q8Matrix& w) {
    return {.scales = w.scales.data(), .values = w.values.data(), .rows = w.rows, .cols = w.cols};
}

}  // namespace

static_assert(fs::kQ8Block == aios::nn::kQ8Block);

TEST_CASE("freestanding f16_to_f32 equals the hosted one on every half (M5.60)") {
    for (std::uint32_t h = 0; h <= 0xFFFFU; ++h) {
        const auto half = static_cast<std::uint16_t>(h);
        CAPTURE(h);
        REQUIRE(std::bit_cast<std::uint32_t>(fs::f16_to_f32(half)) ==
                std::bit_cast<std::uint32_t>(aios::nn::f16_to_f32(half)));
    }
}

TEST_CASE("freestanding q8_matvec is hosted q8_matmul of one row, bit for bit (M5.60)") {
    struct Case {
        std::size_t rows;
        std::size_t cols;
    };
    std::uint64_t seed = 60;
    for (const Case c : {Case{1, 32}, Case{3, 64}, Case{17, 96}, Case{41, 256}}) {
        CAPTURE(c.rows);
        CAPTURE(c.cols);
        const Q8Matrix w = random_q8(c.rows, c.cols, seed++);
        aios::nn::SplitMix64 rng(seed++);
        Tensor x(Shape{1, c.cols});
        for (float& v : x.data()) {
            v = rng.uniform() - 0.5F;
        }
        const Tensor want = aios::nn::q8_matmul(x, w).value();
        std::vector<float> scratch(c.cols);
        std::vector<float> got(c.rows);
        REQUIRE(fs::q8_matvec(x.data().data(), ref_of(w), scratch.data(), got.data()));
        for (std::size_t j = 0; j < c.rows; ++j) {
            CHECK(std::bit_cast<std::uint32_t>(got[j]) == std::bit_cast<std::uint32_t>(want.data()[j]));
        }
    }
}

TEST_CASE("freestanding q8_matvec keeps the NaN policy and refuses partial blocks (M5.60)") {
    const Q8Matrix w = random_q8(2, 32, 7);
    std::vector<float> x(32, 0.25F);
    x[5] = __builtin_nanf("");
    std::vector<float> scratch(32);
    std::vector<float> got(2);
    REQUIRE(fs::q8_matvec(x.data(), ref_of(w), scratch.data(), got.data()));
    CHECK(std::bit_cast<std::uint32_t>(got[0]) == 0x7fc00000U);
    CHECK(std::bit_cast<std::uint32_t>(got[1]) == 0x7fc00000U);
    fs::Q8Ref partial = ref_of(w);
    partial.cols = 31;
    CHECK_FALSE(fs::q8_matvec(x.data(), partial, scratch.data(), got.data()));
}

TEST_CASE("freestanding q8_matvec edge cases match hosted q8_matmul (M5.67)") {
    const auto same_as_hosted = [](const Q8Matrix& w, const std::vector<float>& xs) {
        Tensor x(Shape{1, w.cols});
        std::copy(xs.begin(), xs.end(), x.data().begin());
        const Tensor want = aios::nn::q8_matmul(x, w).value();
        std::vector<float> scratch(w.cols);
        std::vector<float> got(w.rows);
        REQUIRE(fs::q8_matvec(xs.data(), ref_of(w), scratch.data(), got.data()));
        for (std::size_t j = 0; j < w.rows; ++j) {
            CAPTURE(j);
            CHECK(std::bit_cast<std::uint32_t>(got[j]) == std::bit_cast<std::uint32_t>(want.data()[j]));
        }
        return got;
    };
    SUBCASE("a width above 4096 folds several canonical blocks") {
        for (const std::size_t cols : {std::size_t{4128}, std::size_t{8192}, std::size_t{12320}}) {
            CAPTURE(cols);
            const Q8Matrix w = random_q8(3, cols, cols);
            aios::nn::SplitMix64 rng(cols + 1);
            std::vector<float> x(cols);
            for (float& v : x) {
                v = rng.uniform() - 0.5F;
            }
            (void)same_as_hosted(w, x);
        }
    }
    SUBCASE("non-finite and signed-zero scales") {
        Q8Matrix w = random_q8(5, 64, 67);
        w.scales[0] = 0x7C00U;  // +inf: row 0
        w.scales[3] = 0xFC00U;  // -inf: row 1, second block
        w.scales[4] = 0x7E01U;  // NaN with a payload: row 2
        w.scales[6] = 0x8000U;  // -0: row 3
        w.scales[7] = 0x8000U;
        w.scales[8] = 0x0000U;  // +0: row 4
        w.scales[9] = 0x0000U;
        std::vector<float> x(64, 0.5F);
        const std::vector<float> got = same_as_hosted(w, x);
        CHECK(std::bit_cast<std::uint32_t>(got[2]) == 0x7fc00000U);  // canonical NaN, payload not leaked
        CHECK(got[3] == 0.0F);
        CHECK(got[4] == 0.0F);
    }
}

TEST_CASE("freestanding q8_matvec leaves out and scratch untouched on an invalid width (M5.67)") {
    const Q8Matrix w = random_q8(2, 64, 9);
    std::vector<float> x(64, 1.0F);
    std::vector<float> scratch(64, -7.0F);
    std::vector<float> got(2, -9.0F);
    for (const std::size_t cols : {std::size_t{1}, std::size_t{31}, std::size_t{33}, std::size_t{63}}) {
        CAPTURE(cols);
        fs::Q8Ref bad = ref_of(w);
        bad.cols = cols;
        CHECK_FALSE(fs::q8_matvec(x.data(), bad, scratch.data(), got.data()));
        CHECK(got == std::vector<float>(2, -9.0F));
        CHECK(scratch == std::vector<float>(64, -7.0F));
    }
}

TEST_CASE(
    "freestanding q8_matvec is hosted q8_matmul for many rows, across a reduction block and with inf/NaN scales "
    "(M5.82)") {
    std::uint64_t seed = 82;
    for (const std::size_t rows : {std::size_t{4}, std::size_t{5}, std::size_t{7}, std::size_t{8}, std::size_t{13}}) {
        // 4128 = 4096 + 32 crosses one reduction block (kBlock) boundary.
        for (const std::size_t cols : {std::size_t{32}, std::size_t{64}, std::size_t{160}, std::size_t{4128}}) {
            CAPTURE(rows);
            CAPTURE(cols);
            Q8Matrix w = random_q8(rows, cols, seed++);
            if (cols == 64) {
                w.scales[1] = 0x7c00U;            // +inf scale in row 0: inf * 0 values give NaN, others inf
                w.scales[(2 * 2) + 0] = 0xfe00U;  // a NaN scale with a payload in row 2
            }
            aios::nn::SplitMix64 rng(seed++);
            Tensor x(Shape{1, cols});
            for (float& v : x.data()) {
                v = (rng.uniform() - 0.5F) * static_cast<float>(1U << (rng.next() % 16U));
            }
            const Tensor want = aios::nn::q8_matmul(x, w).value();
            std::vector<float> scratch(cols);
            std::vector<float> got(rows, 42.0F);
            REQUIRE(fs::q8_matvec(x.data().data(), ref_of(w), scratch.data(), got.data()));
            for (std::size_t j = 0; j < rows; ++j) {
                CAPTURE(j);
                CHECK(std::bit_cast<std::uint32_t>(got[j]) == std::bit_cast<std::uint32_t>(want.data()[j]));
            }
        }
    }
}

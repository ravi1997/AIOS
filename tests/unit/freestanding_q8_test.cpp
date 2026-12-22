// M5.60: the freestanding Q8_0 matvec is the hosted Q8_0 path, bit for bit.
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

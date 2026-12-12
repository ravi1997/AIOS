#include "aios/nn/q8.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/gguf.hpp"
#include "aios/nn/reduce.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/rng.hpp"
#include "aios/nn/tensor.hpp"

using aios::nn::Q8Matrix;
using aios::nn::Shape;
using aios::nn::Tensor;

namespace {

/// Random Q8_0 weights: f16 scales with exponents around 2^-6 (sign included), int8 values in [-128, 127].
Q8Matrix random_q8(std::size_t rows, std::size_t cols, std::uint64_t seed) {
    aios::nn::SplitMix64 rng(seed);
    Q8Matrix w{.rows = rows, .cols = cols, .scales = {}, .values = {}};
    for (std::size_t b = 0; b < rows * cols / aios::nn::kQ8Block; ++b) {
        const auto r = rng.next();
        // sign | exponent 3..12 (biased) | 10-bit mantissa
        w.scales.push_back(static_cast<std::uint16_t>(((r & 1U) << 15U) | (((3U + ((r >> 1U) % 10U)) & 0x1FU) << 10U) |
                                                      ((r >> 8U) & 0x3FFU)));
    }
    for (std::size_t i = 0; i < rows * cols; ++i) {
        w.values.push_back(static_cast<std::int8_t>(static_cast<std::uint8_t>(rng.next() & 0xFFU)));
    }
    return w;
}

Tensor random_x(std::size_t m, std::size_t k, std::uint64_t seed) {
    aios::nn::SplitMix64 rng(seed);
    Tensor x(Shape{m, k});
    for (float& v : x.data()) {
        v = rng.uniform() - 0.5F;
    }
    return x;
}

/// The definition q8_matmul must reproduce: dequantise everything, then the reference matmul.
Tensor expected_product(const Tensor& x, const Q8Matrix& w) {
    const Tensor wt = aios::nn::ref::transpose(aios::nn::dequantize(w)).value();
    return aios::nn::ref::matmul(x, wt).value();
}

}  // namespace

TEST_CASE("Q8_0 dequantisation is d * q per 32-element block, exactly") {
    Q8Matrix w{.rows = 1, .cols = 64, .scales = {0x3C00, 0xB800}, .values = std::vector<std::int8_t>(64)};  // 1, -0.5
    w.values[0] = 3;
    w.values[31] = -128;
    w.values[32] = 7;
    w.values[63] = 127;
    const Tensor d = aios::nn::dequantize(w);
    CHECK(d.shape() == Shape{1, 64});
    CHECK(d.data()[0] == 3.0F);
    CHECK(d.data()[31] == -128.0F);
    CHECK(d.data()[32] == -3.5F);
    CHECK(d.data()[63] == -63.5F);
    CHECK(d.data()[1] == 0.0F);
}

TEST_CASE("q8_matmul is bit-identical to dequantise-then-matmul") {
    for (const std::size_t k : {32U, 96U, 4096U + 64U}) {  // the last crosses a canonical reduction block
        const Q8Matrix w = random_q8(5, k, k);
        const Tensor x = random_x(3, k, k + 1);
        const auto y = aios::nn::q8_matmul(x, w);
        REQUIRE(y.has_value());
        CHECK(y->shape() == Shape{3, 5});                        // NOLINT(bugprone-unchecked-optional-access)
        CHECK(aios::nn::bit_equal(*y, expected_product(x, w)));  // NOLINT(bugprone-unchecked-optional-access)
    }
}

TEST_CASE("q8_matmul follows the reference NaN policy for infinite and NaN scales") {
    Q8Matrix w = random_q8(3, 64, 9);
    w.scales[0] = 0x7C00;  // +inf: inf * 0 in the row gives NaN
    w.scales[2] = 0x7E01;  // row 1, block 0: NaN with a payload
    const Tensor x = random_x(2, 64, 10);
    const auto y = aios::nn::q8_matmul(x, w);
    REQUIRE(y.has_value());
    CHECK(aios::nn::bit_equal(*y, expected_product(x, w)));            // NOLINT(bugprone-unchecked-optional-access)
    CHECK(std::bit_cast<std::uint32_t>(y->data()[1]) == 0x7fc00000U);  // NOLINT(bugprone-unchecked-optional-access)
}

TEST_CASE("q8_matmul refuses mismatched shapes and malformed matrices") {
    const Q8Matrix w = random_q8(2, 64, 1);
    CHECK(aios::nn::q8_matmul(random_x(2, 32, 2), w).error() == aios::nn::TensorError::ShapeMismatch);
    CHECK(aios::nn::q8_matmul(Tensor(Shape{64}), w).error() == aios::nn::TensorError::RankMismatch);
    Q8Matrix short_scales = w;
    short_scales.scales.pop_back();
    CHECK(aios::nn::q8_matmul(random_x(1, 64, 3), short_scales).error() == aios::nn::TensorError::ShapeMismatch);
    Q8Matrix ragged = random_q8(1, 64, 4);
    ragged.cols = 48;  // not a whole number of blocks
    ragged.values.resize(48);
    CHECK(aios::nn::q8_matmul(random_x(1, 48, 5), ragged).error() == aios::nn::TensorError::ShapeMismatch);
}

TEST_CASE("a Q8_0 GGUF tensor can be read without dequantising it") {
    const Q8Matrix w = random_q8(4, 64, 11);
    // Build a one-tensor GGUF file: dims {64, 4}, type Q8_0, offset 0.
    std::vector<std::uint8_t> f;
    const auto put = [&f](std::uint64_t v, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            f.push_back(static_cast<std::uint8_t>(v >> (8U * i)));
        }
    };
    put(0x46554747U, 4);
    put(3, 4);
    put(1, 8);
    put(0, 8);
    put(1, 8);
    f.push_back('w');
    put(2, 4);
    put(64, 8);
    put(4, 8);
    put(8, 4);  // Q8_0
    put(0, 8);
    while (f.size() % 32 != 0) {
        f.push_back(0);
    }
    for (std::size_t b = 0; b < w.scales.size(); ++b) {
        put(w.scales[b], 2);
        for (std::size_t j = 0; j < aios::nn::kQ8Block; ++j) {
            f.push_back(static_cast<std::uint8_t>(w.values[(b * aios::nn::kQ8Block) + j]));
        }
    }
    const auto file = aios::nn::parse_gguf(f);
    REQUIRE(file.has_value());
    const auto q = aios::nn::read_q8_0_tensor(*file, f, "w");  // NOLINT(bugprone-unchecked-optional-access)
    REQUIRE(q.has_value());
    CHECK(q->rows == 4);           // NOLINT(bugprone-unchecked-optional-access)
    CHECK(q->cols == 64);          // NOLINT(bugprone-unchecked-optional-access)
    CHECK(q->scales == w.scales);  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(q->values == w.values);  // NOLINT(bugprone-unchecked-optional-access)
    // ...and it agrees with the dequantising reader.
    const auto t = aios::nn::read_f32_tensor(*file, f, "w");  // NOLINT(bugprone-unchecked-optional-access)
    REQUIRE(t.has_value());
    CHECK(aios::nn::bit_equal(*t, aios::nn::dequantize(*q)));  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(aios::nn::read_q8_0_tensor(*file, f, "nope").error() == aios::nn::GgufError::NoSuchTensor);  // NOLINT
}

TEST_CASE("f32_to_f16 inverts f16_to_f32 on every non-NaN half, and rounds to nearest even") {
    for (std::uint32_t h = 0; h <= 0xFFFFU; ++h) {
        const auto half = static_cast<std::uint16_t>(h);
        if ((half & 0x7C00U) == 0x7C00U && (half & 0x3FFU) != 0) {
            continue;  // NaN: checked below
        }
        REQUIRE(aios::nn::f32_to_f16(aios::nn::f16_to_f32(half)) == half);
    }
    using aios::nn::f32_to_f16;
    CHECK(f32_to_f16(1.0F + 0x1p-11F) == 0x3C00);    // halfway: ties to even (down)
    CHECK(f32_to_f16(1.0F + 0x3p-11F) == 0x3C02);    // halfway: ties to even (up)
    CHECK(f32_to_f16(1.0F + 0x1.8p-11F) == 0x3C01);  // above halfway
    CHECK(f32_to_f16(65519.0F) == 0x7BFF);           // largest half
    CHECK(f32_to_f16(65520.0F) == 0x7C00);           // rounds to infinity
    CHECK(f32_to_f16(-1e30F) == 0xFC00);
    CHECK(f32_to_f16(0x1p-25F) == 0x0000);  // halfway to the smallest subnormal: even
    CHECK(f32_to_f16(0x1.000002p-25F) == 0x0001);
    CHECK(f32_to_f16(0x1.8p-24F) == 0x0002);    // 1.5 subnormal units: ties to even
    CHECK(f32_to_f16(0x1.ffcp-15F) == 0x0400);  // rounds up into the smallest normal
    CHECK(f32_to_f16(-0.0F) == 0x8000);
    CHECK(f32_to_f16(std::bit_cast<float>(0x7FC02000U)) == 0x7E01);  // quiet NaN keeps its top payload
    CHECK(f32_to_f16(std::bit_cast<float>(0x7F800001U)) == 0x7E00);  // a NaN never becomes infinity
}

TEST_CASE("quantize_q8_0 follows ggml: d = max|x| / 127 stored as F16, q = round(x / d)") {
    Tensor w(Shape{2, 64});
    aios::nn::SplitMix64 rng(5);
    for (float& v : w.data()) {
        v = (rng.uniform() - 0.5F) * 3.0F;
    }
    for (std::size_t c = 32; c < 64; ++c) {
        w.at(1, c) = 0.0F;  // an all-zero block
    }
    w.at(0, 5) = -2.0F;  // block 0 maximum: d = 2/127, q = -127
    for (std::size_t c = 0; c < 32; ++c) {
        if (c != 5) {
            w.at(0, c) = w.at(0, c) * 0.5F;  // keep |x| < 2 elsewhere in block 0
        }
    }
    const Q8Matrix q = aios::nn::quantize_q8_0(w);
    REQUIRE(aios::nn::well_formed(q));
    CHECK(q.scales[0] == aios::nn::f32_to_f16(2.0F / 127.0F));
    CHECK(q.values[5] == -127);
    CHECK(q.scales[3] == 0);
    CHECK(q.values[64 + 40] == 0);
    // Every element lands within half a step (plus the F16 rounding of d) of its original value.
    const Tensor back = aios::nn::dequantize(q);
    for (std::size_t i = 0; i < w.numel(); ++i) {
        const float d = aios::nn::f16_to_f32(q.scales[i / aios::nn::kQ8Block]);
        const float err = back.data()[i] - w.data()[i];
        CHECK((err < 0.0F ? -err : err) <= (0.5F * d) + (0.01F * d * 127.0F));
    }
    CHECK_THROWS_AS((void)aios::nn::quantize_q8_0(Tensor(Shape{1, 48})), std::invalid_argument);
    Tensor bad(Shape{1, 32});
    bad.data()[3] = std::numeric_limits<float>::infinity();
    CHECK_THROWS_AS((void)aios::nn::quantize_q8_0(bad), std::invalid_argument);
}

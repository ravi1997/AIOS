#include "aios/nn/q4.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include <doctest/doctest.h>

#include "aios/nn/gguf.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/rng.hpp"
#include "aios/nn/tensor.hpp"

using namespace aios::nn;

namespace {

Tensor random_tensor(Shape shape, std::uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor t(shape);
    for (float& x : t.data()) {
        x = (rng.uniform() * 2.0F) - 1.0F;
    }
    return t;
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace

TEST_CASE("Q4_0 quantises like ggml's reference: d = max / -8, q = min(15, trunc(x / d + 8.5))") {
    Tensor w(Shape{1, kQ4Block});
    for (std::size_t j = 0; j < kQ4Block; ++j) {
        w.data()[j] = static_cast<float>(j) - 16.0F;  // -16 .. 15: the extreme is -16, so d = 2
    }
    const Q4Matrix q = quantize_q4_0(w);
    REQUIRE(well_formed(q));
    REQUIRE(q.scales.size() == 1);
    CHECK(f16_to_f32(q.scales[0]) == 2.0F);
    REQUIRE(q.quants.size() == kQ4Block / 2);
    // Byte j holds element j in its low nibble and element j + 16 in its high nibble.
    CHECK((q.quants[0] & 0x0FU) == 0);   // -16 / 2 + 8.5 = 0.5 -> 0
    CHECK((q.quants[0] >> 4U) == 8);     // element 16 is 0: 8.5 -> 8
    CHECK((q.quants[15] >> 4U) == 15);   // element 31 is 15: 16 clamps to 15
    CHECK((q.quants[15] & 0x0FU) == 8);  // element 15 is -1: 8.0 -> 8
    const Tensor back = dequantize(q);
    CHECK(back.data()[0] == -16.0F);
    CHECK(back.data()[16] == 0.0F);
    CHECK(back.data()[31] == 14.0F);  // (15 - 8) * 2
    CHECK(back.data()[15] == 0.0F);   // (8 - 8) * 2: -1 rounds to the nearest step
}

TEST_CASE("Q4_0 of an all-zero block is all zeros, and the error stays within one step") {
    const Tensor zero(Shape{2, kQ4Block});
    const Q4Matrix z = quantize_q4_0(zero);
    const Tensor zeros = dequantize(z);
    for (const float v : zeros.data()) {
        CHECK(v == 0.0F);  // -0: d = 0 / -8 is -0, as in ggml
    }

    const Tensor w = random_tensor(Shape{3, 2 * kQ4Block}, 7);
    const Q4Matrix q = quantize_q4_0(w);
    const Tensor back = dequantize(q);
    for (std::size_t i = 0; i < w.numel(); ++i) {
        const float d = std::fabs(f16_to_f32(q.scales[i / kQ4Block]));
        CHECK(std::fabs(back.data()[i] - w.data()[i]) <= d * 1.01F);
    }
}

TEST_CASE("quantize_q4_0 refuses non-finite input and partial blocks") {
    Tensor w(Shape{1, kQ4Block});
    w.data()[3] = std::numeric_limits<float>::infinity();
    CHECK_THROWS_AS((void)quantize_q4_0(w), std::invalid_argument);
    w.data()[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_AS((void)quantize_q4_0(w), std::invalid_argument);
    CHECK_THROWS_AS((void)quantize_q4_0(Tensor(Shape{1, 16})), std::invalid_argument);
    CHECK_THROWS_AS((void)quantize_q4_0(Tensor(Shape{kQ4Block})), std::invalid_argument);
}

TEST_CASE("q4_matmul is bit-identical to matmul with the dequantised transpose") {
    const Q4Matrix w = quantize_q4_0(random_tensor(Shape{5, 3 * kQ4Block}, 11));
    const Tensor x = random_tensor(Shape{4, 3 * kQ4Block}, 12);
    const auto y = q4_matmul(x, w);
    REQUIRE(y.has_value());
    CHECK(y->shape() == Shape{4, 5});
    const Tensor expected = *ref::matmul(x, *ref::transpose(dequantize(w)));
    CHECK(same_bits(y->data(), expected.data()));

    CHECK(q4_matmul(Tensor(Shape{3 * kQ4Block}), w).error() == TensorError::RankMismatch);
    CHECK(q4_matmul(Tensor(Shape{4, 2 * kQ4Block}), w).error() == TensorError::ShapeMismatch);
    Q4Matrix broken = w;
    broken.quants.pop_back();
    CHECK_FALSE(well_formed(broken));
    CHECK(q4_matmul(x, broken).error() == TensorError::ShapeMismatch);
    CHECK_THROWS_AS((void)dequantize(broken), std::invalid_argument);
}

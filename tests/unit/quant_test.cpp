#include "aios/nn/quant.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include <doctest/doctest.h>

#include "aios/nn/reference_ops.hpp"
#include "aios/nn/rng.hpp"

using namespace aios::nn;

namespace {

Tensor random_tensor(Shape shape, std::uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor t(shape);
    for (float& x : t.data()) x = (rng.uniform() * 2.0F) - 1.0F;
    return t;
}

}  // namespace

TEST_CASE("per-row symmetric int8 quantization round-trips within half a step") {
    const Tensor w = random_tensor(Shape{5, 33}, 1);
    const QuantizedMatrix q = quantize_rows(w);
    CHECK(q.rows == 5);
    CHECK(q.cols == 33);
    const Tensor back = dequantize(q);
    for (std::size_t r = 0; r < 5; ++r) {
        for (std::size_t c = 0; c < 33; ++c) {
            CHECK(std::fabs(back.at(r, c) - w.at(r, c)) <= (q.scales[r] * 0.5F) + 1e-7F);
        }
    }
    for (const std::int8_t v : q.values) CHECK(v >= -127);
}

TEST_CASE("rounding is half away from zero and a zero row has scale 0") {
    const auto w = *Tensor::from(Shape{2, 3}, {127, 0.5F, -0.5F, 0, 0, 0});
    const QuantizedMatrix q = quantize_rows(w);
    CHECK(q.scales[0] == 1.0F);
    CHECK(q.values[1] == 1);
    CHECK(q.values[2] == -1);
    CHECK(q.scales[1] == 0.0F);
    CHECK(q.values[4] == 0);
}

TEST_CASE("quantized matmul approximates the float matmul") {
    const Tensor x = random_tensor(Shape{4, 64}, 2);
    const Tensor w = random_tensor(Shape{64, 10}, 3);
    const QuantizedMatrix wt = quantize_rows(*ref::transpose(w));  // one scale per output column
    const Tensor y = qmatmul(x, wt);
    const Tensor exact = *ref::matmul(x, w);
    CHECK(y.shape() == Shape{4, 10});
    for (std::size_t i = 0; i < y.numel(); ++i) CHECK(std::fabs(y.data()[i] - exact.data()[i]) < 0.05F);
}

TEST_CASE("integer accumulation makes the result independent of summation order") {
    const Tensor x = random_tensor(Shape{3, 200}, 4);
    const QuantizedMatrix wt = quantize_rows(random_tensor(Shape{7, 200}, 5));
    const QuantizedMatrix xq = quantize_rows(x);
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 7; ++j) {
            std::int32_t reversed = 0;
            for (std::size_t p = 200; p-- > 0;) {
                reversed += std::int32_t{xq.values[(i * 200) + p]} * std::int32_t{wt.values[(j * 200) + p]};
            }
            CHECK(int_dot(xq, i, wt, j) == reversed);
        }
    }
}

TEST_CASE("qmatmul refuses mismatched widths and widths that could overflow int32") {
    const QuantizedMatrix wt = quantize_rows(random_tensor(Shape{2, 8}, 6));
    CHECK_THROWS_AS((void)qmatmul(Tensor(Shape{1, 9}), wt), std::invalid_argument);
    CHECK(kMaxQuantK * 127 * 127 <= 2147483647ULL);
}

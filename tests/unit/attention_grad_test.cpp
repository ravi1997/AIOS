#include "aios/nn/attention_grad.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>

#include <doctest/doctest.h>

#include "aios/nn/attention.hpp"
#include "aios/nn/math.hpp"
#include "aios/nn/rng.hpp"
#include "aios/nn/tensor.hpp"

using aios::nn::Shape;
using aios::nn::Tensor;

namespace {

Tensor random(Shape shape, std::uint64_t seed, float scale = 1.0F) {
    aios::nn::SplitMix64 rng(seed);
    Tensor t(shape);
    for (float& v : t.data()) {
        v = (rng.uniform() - 0.5F) * 2.0F * scale;
    }
    return t;
}

/// L = sum(f(x) * r), accumulated in double.
double loss(const Tensor& y, const Tensor& r) {
    double l = 0.0;
    for (std::size_t i = 0; i < y.numel(); ++i) {
        l += static_cast<double>(y.data()[i]) * static_cast<double>(r.data()[i]);
    }
    return l;
}

/// Checks analytic dL/dx against central differences of L(x) = sum(f(x) * r).
void check_gradient(const std::function<Tensor(const Tensor&)>& f, Tensor x, const Tensor& r, const Tensor& analytic) {
    REQUIRE(analytic.shape() == x.shape());
    constexpr float kH = 1e-2F;
    for (std::size_t i = 0; i < x.numel(); ++i) {
        const float keep = x.data()[i];
        x.data()[i] = keep + kH;
        const double up = loss(f(x), r);
        x.data()[i] = keep - kH;
        const double down = loss(f(x), r);
        x.data()[i] = keep;
        const double numeric = (up - down) / (2.0 * static_cast<double>(kH));
        const auto a = static_cast<double>(analytic.data()[i]);
        CHECK(std::abs(a - numeric) <= 3e-3 * (1.0 + std::abs(a)));
    }
}

}  // namespace

TEST_CASE("softmax_rows_backward matches finite differences") {
    const Tensor x = random(Shape{3, 5}, 1, 2.0F);
    const Tensor r = random(Shape{3, 5}, 2);
    const Tensor dx = aios::nn::ref::softmax_rows_backward(aios::nn::ref::softmax_rows(x), r);
    check_gradient([](const Tensor& t) { return aios::nn::ref::softmax_rows(t); }, x, r, dx);
}

TEST_CASE("rms_norm_rows_backward matches finite differences for the input and the gain") {
    const Tensor x = random(Shape{3, 6}, 3);
    const Tensor gain = random(Shape{6}, 4);
    const Tensor r = random(Shape{3, 6}, 5);
    constexpr float kEps = 1e-5F;
    const auto g = aios::nn::ref::rms_norm_rows_backward(x, gain, kEps, r);
    check_gradient([&](const Tensor& t) { return aios::nn::ref::rms_norm_rows(t, gain, kEps); }, x, r, g.dx);
    check_gradient([&](const Tensor& t) { return aios::nn::ref::rms_norm_rows(x, t, kEps); }, gain, r, g.dgain);
}

TEST_CASE("causal_attention_backward matches finite differences for q, k and v") {
    const Tensor q = random(Shape{4, 3}, 6);
    const Tensor k = random(Shape{4, 3}, 7);
    const Tensor v = random(Shape{4, 2}, 8);
    const Tensor r = random(Shape{4, 2}, 9);
    const auto g = aios::nn::ref::causal_attention_backward(q, k, v, r);
    using aios::nn::ref::causal_attention;
    check_gradient([&](const Tensor& t) { return causal_attention(t, k, v); }, q, r, g.dq);
    check_gradient([&](const Tensor& t) { return causal_attention(q, t, v); }, k, r, g.dk);
    check_gradient([&](const Tensor& t) { return causal_attention(q, k, t); }, v, r, g.dv);
    // Causality: the last key and value only reach the last row, so with dout zero there, they get 0.
    Tensor masked = r;
    masked.at(3, 0) = 0.0F;
    masked.at(3, 1) = 0.0F;
    const auto m = aios::nn::ref::causal_attention_backward(q, k, v, masked);
    CHECK(m.dk.at(3, 0) == 0.0F);
    CHECK(m.dv.at(3, 1) == 0.0F);
}

TEST_CASE("silu_backward matches finite differences") {
    const Tensor x = random(Shape{2, 7}, 10, 4.0F);
    const Tensor r = random(Shape{2, 7}, 11);
    const auto silu = [](const Tensor& t) {
        Tensor y = t;
        for (float& v : y.data()) {
            v = v * aios::nn::math::sigmoid(v);
        }
        return y;
    };
    check_gradient(silu, x, r, aios::nn::ref::silu_backward(x, r));
}

TEST_CASE("backward passes are deterministic and refuse mismatched shapes") {
    const Tensor q = random(Shape{5, 4}, 12);
    const Tensor r = random(Shape{5, 4}, 13);
    const auto a = aios::nn::ref::causal_attention_backward(q, q, q, r);
    const auto b = aios::nn::ref::causal_attention_backward(q, q, q, r);
    CHECK(aios::nn::bit_equal(a.dq, b.dq));
    CHECK(aios::nn::bit_equal(a.dk, b.dk));
    CHECK_THROWS_AS((void)aios::nn::ref::softmax_rows_backward(q, Tensor(Shape{4, 5})), std::invalid_argument);
    CHECK_THROWS_AS((void)aios::nn::ref::rms_norm_rows_backward(q, Tensor(Shape{5}), 1e-5F, r), std::invalid_argument);
    CHECK_THROWS_AS((void)aios::nn::ref::causal_attention_backward(q, q, q, Tensor(Shape{5, 3})),
                    std::invalid_argument);
    CHECK_THROWS_AS((void)aios::nn::ref::silu_backward(q, Tensor(Shape{20})), std::invalid_argument);
}

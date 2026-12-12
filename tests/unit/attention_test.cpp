#include "aios/nn/attention.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <doctest/doctest.h>

#include "aios/nn/reference_ops.hpp"

using namespace aios::nn;

TEST_CASE("softmax rows are a probability distribution and ignore -inf") {
    const auto x = *Tensor::from(Shape{2, 3}, {1, 2, 3, 0, -std::numeric_limits<float>::infinity(), 0});
    const Tensor p = ref::softmax_rows(x);
    CHECK(p.at(0, 2) > p.at(0, 1));
    CHECK(p.at(0, 1) > p.at(0, 0));
    CHECK(static_cast<double>(p.at(0, 0) + p.at(0, 1) + p.at(0, 2)) == doctest::Approx(1.0).epsilon(1e-6));
    CHECK(p.at(1, 0) == 0.5F);
    CHECK(p.at(1, 1) == 0.0F);
    CHECK(p.at(1, 2) == 0.5F);
    CHECK(static_cast<double>(p.at(0, 2)) == doctest::Approx(0.665240955).epsilon(1e-6));
}

TEST_CASE("softmax is safe for large logits") {
    const auto x = *Tensor::from(Shape{1, 2}, {1000, 1000});
    const Tensor p = ref::softmax_rows(x);
    CHECK(p.at(0, 0) == 0.5F);
}

TEST_CASE("rms norm scales each row to unit root mean square, then applies the gain") {
    const auto x = *Tensor::from(Shape{2, 2}, {3, 4, 0, 0});
    const auto gain = *Tensor::from(Shape{2}, {1, 2});
    const Tensor y = ref::rms_norm_rows(x, gain, 0.0F);
    // rms of (3, 4) is sqrt(12.5)
    CHECK(static_cast<double>(y.at(0, 0)) == doctest::Approx(3.0 / std::sqrt(12.5)).epsilon(1e-6));
    CHECK(static_cast<double>(y.at(0, 1)) == doctest::Approx(2.0 * 4.0 / std::sqrt(12.5)).epsilon(1e-6));
    const Tensor z = ref::rms_norm_rows(x, gain, 1e-5F);
    CHECK(z.at(1, 0) == 0.0F);  // eps keeps an all-zero row finite
    CHECK_THROWS_AS((void)ref::rms_norm_rows(x, Tensor(Shape{3}), 0.0F), std::invalid_argument);
}

TEST_CASE("causal attention: the first position sees only itself") {
    const auto q = *Tensor::from(Shape{3, 2}, {1, 0, 0, 1, 1, 1});
    const auto k = *Tensor::from(Shape{3, 2}, {1, 0, 0, 1, 1, 1});
    const auto v = *Tensor::from(Shape{3, 2}, {10, 20, 30, 40, 50, 60});
    const Tensor out = ref::causal_attention(q, k, v);
    CHECK(out.shape() == Shape{3, 2});
    CHECK(out.at(0, 0) == 10.0F);
    CHECK(out.at(0, 1) == 20.0F);
}

TEST_CASE("causal attention: zero queries average the visible values") {
    const Tensor q(Shape{2, 2});
    const auto k = *Tensor::from(Shape{2, 2}, {5, 1, -3, 2});
    const auto v = *Tensor::from(Shape{2, 2}, {2, 4, 6, 8});
    const Tensor out = ref::causal_attention(q, k, v);
    CHECK(out.at(1, 0) == 4.0F);
    CHECK(out.at(1, 1) == 6.0F);
}

TEST_CASE("causal attention: changing a later token never changes an earlier output, bit for bit") {
    auto q = *Tensor::from(Shape{4, 3}, {0.1F, 0.2F, 0.3F, -0.5F, 0.4F, 0.9F, 0.7F, -0.1F, 0.2F, 0.3F, 0.3F, -0.8F});
    auto k = q;
    auto v = *Tensor::from(Shape{4, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    const Tensor before = ref::causal_attention(q, k, v);
    for (float& x : k.data().subspan(9)) x = 42.0F;
    for (float& x : v.data().subspan(9)) x = -7.0F;
    q.data()[11] = 3.0F;
    const Tensor after = ref::causal_attention(q, k, v);
    for (std::size_t i = 0; i < 9; ++i)
        CHECK(std::bit_cast<std::uint32_t>(before.data()[i]) == std::bit_cast<std::uint32_t>(after.data()[i]));
}

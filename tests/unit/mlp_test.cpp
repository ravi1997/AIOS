#include "aios/nn/mlp.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/rng.hpp"
#include "aios/nn/tensor.hpp"

using namespace aios::nn;

namespace {

const std::array<std::size_t, 3> kXorSizes{2, 8, 2};

Tensor xor_inputs() {
    return *Tensor::from(Shape{4, 2}, {0, 0, 0, 1, 1, 0, 1, 1});
}
const std::array<std::size_t, 4> kXorLabels{0, 1, 1, 0};

std::size_t argmax_row(const Tensor& t, std::size_t row) {
    std::size_t best = 0;
    for (std::size_t j = 1; j < t.shape()[1]; ++j) {
        if (t.at(row, j) > t.at(row, best)) best = j;
    }
    return best;
}

Mlp train_xor(std::uint64_t seed, Activation act, int steps) {
    Mlp net(kXorSizes, act, seed);
    const Tensor x = xor_inputs();
    for (int i = 0; i < steps; ++i) (void)net.train_step(x, kXorLabels, 0.5F);
    return net;
}

}  // namespace

TEST_CASE("splitmix64 is a fixed sequence and uniform floats lie in [0, 1)") {
    SplitMix64 a(1);
    SplitMix64 b(1);
    CHECK(a.next() == 0x910a2dec89025cc1ULL);  // reference value of SplitMix64 seeded with 1
    CHECK(b.next() == 0x910a2dec89025cc1ULL);
    for (int i = 0; i < 1000; ++i) {
        const float u = a.uniform();
        CHECK(u >= 0.0F);
        CHECK(u < 1.0F);
    }
}

TEST_CASE("initialisation is a pure function of the seed") {
    const Mlp a(kXorSizes, Activation::Tanh, 7);
    const Mlp b(kXorSizes, Activation::Tanh, 7);
    const Mlp c(kXorSizes, Activation::Tanh, 8);
    CHECK(a.param_hash() == b.param_hash());
    CHECK(a.param_hash() != c.param_hash());
    REQUIRE(a.layers().size() == 2);
    CHECK(a.layers()[0].w.shape() == Shape{2, 8});
    CHECK(a.layers()[0].b.shape() == Shape{8});
    CHECK(a.layers()[1].w.shape() == Shape{8, 2});
}

TEST_CASE("forward maps a batch to one row of logits per input") {
    const Mlp net(kXorSizes, Activation::Relu, 3);
    const Tensor y = net.forward(xor_inputs());
    CHECK(y.shape() == Shape{4, 2});
    CHECK_THROWS_AS((void)net.forward(Tensor(Shape{4, 3})), std::invalid_argument);
}

TEST_CASE("backprop gradients match finite differences") {
    for (const Activation act : {Activation::Tanh, Activation::Relu}) {
        Mlp net(std::array<std::size_t, 3>{3, 4, 3}, act, 11);
        const auto x = *Tensor::from(Shape{2, 3}, {0.3F, -0.7F, 0.2F, 0.9F, 0.1F, -0.4F});
        const std::array<std::size_t, 2> labels{2, 0};
        const auto grads = net.gradients(x, labels);
        for (std::size_t l = 0; l < net.layers().size(); ++l) {
            for (std::size_t i = 0; i < net.layers()[l].w.numel(); ++i) {
                const float h = 1e-2F;
                Mlp plus = net;
                Mlp minus = net;
                plus.mutable_layers()[l].w.data()[i] += h;
                minus.mutable_layers()[l].w.data()[i] -= h;
                const float numeric = (plus.loss(x, labels) - minus.loss(x, labels)) / (2.0F * h);
                CAPTURE(l);
                CAPTURE(i);
                CHECK(static_cast<double>(grads[l].w.data()[i]) ==
                      doctest::Approx(static_cast<double>(numeric)).epsilon(0.02).scale(1e-3));
            }
            for (std::size_t i = 0; i < net.layers()[l].b.numel(); ++i) {
                const float h = 1e-2F;
                Mlp plus = net;
                Mlp minus = net;
                plus.mutable_layers()[l].b.data()[i] += h;
                minus.mutable_layers()[l].b.data()[i] -= h;
                const float numeric = (plus.loss(x, labels) - minus.loss(x, labels)) / (2.0F * h);
                CHECK(static_cast<double>(grads[l].b.data()[i]) ==
                      doctest::Approx(static_cast<double>(numeric)).epsilon(0.02).scale(1e-3));
            }
        }
    }
}

TEST_CASE("SGD learns XOR") {
    const Mlp net = train_xor(5, Activation::Tanh, 2000);
    const Tensor y = net.forward(xor_inputs());
    for (std::size_t r = 0; r < 4; ++r) CHECK(argmax_row(y, r) == kXorLabels.at(r));
    CHECK(net.loss(xor_inputs(), kXorLabels) < 0.05F);
}

TEST_CASE("training is bit-for-bit reproducible from the seed") {
    const Mlp a = train_xor(5, Activation::Tanh, 300);
    const Mlp b = train_xor(5, Activation::Tanh, 300);
    CHECK(a.param_hash() == b.param_hash());
    // Golden value: the same on every compiler, build type and machine. If this changes, replay broke.
    CHECK(a.param_hash() == 0x574bcc9979c6dbf2ULL);
}

TEST_CASE("backprop runs its weight and input gradients on AVX2, to the reference's bits (M5.103)") {
    const Mlp net(kXorSizes, Activation::Tanh, 5);
    const Tensor x = xor_inputs();
    const auto kernel_calls = [&](bool with_grads) {
        const std::uint64_t before = avx2::matmul_kernel_calls();
        if (with_grads) {
            (void)net.gradients(x, kXorLabels);
        } else {
            (void)net.loss(x, kXorLabels);
        }
        return avx2::matmul_kernel_calls() - before;
    };
    const std::uint64_t forward = kernel_calls(false);
    const std::uint64_t backward = kernel_calls(true) - forward;
    if (avx2::available()) {
        CHECK(forward == 1);   // the 8-wide hidden layer; the 2-wide output layer stays scalar
        CHECK(backward == 2);  // dW of the hidden layer [2x4]x[4x8] and dA into it [4x2]x[2x8]
    } else {
        CHECK(forward + backward == 0);
    }
    std::uint64_t reference = 0;
    {
        const avx2::ForceReference force;
        reference = train_xor(5, Activation::Tanh, 300).param_hash();
    }
    CHECK(reference == train_xor(5, Activation::Tanh, 300).param_hash());
    CHECK(reference == 0x574bcc9979c6dbf2ULL);
}

TEST_CASE("cross-entropy stays accurate under a large common logit shift") {
    Mlp net(std::array<std::size_t, 2>{1, 2}, Activation::Tanh, 1);
    Dense& out = net.mutable_layers()[0];
    out.w.data()[0] = 0.0F;
    out.w.data()[1] = 0.0F;
    out.b.data()[0] = 1e8F;
    out.b.data()[1] = 1e8F;
    const Tensor x(Shape{1, 1});
    const std::array<std::size_t, 1> label{0};
    CHECK(net.loss(x, label) == doctest::Approx(0.693147).epsilon(1e-6));
}

TEST_CASE("malformed batches and parameters are rejected") {
    Mlp net(kXorSizes, Activation::Tanh, 2);
    const Tensor empty(Shape{0, 2});
    CHECK_THROWS_AS((void)net.loss(empty, std::span<const std::size_t>{}), std::invalid_argument);
    CHECK_THROWS_AS((void)net.gradients(empty, std::span<const std::size_t>{}), std::invalid_argument);
    net.mutable_layers()[0].b = Tensor(Shape{1});
    const Tensor x(Shape{1, 2});
    CHECK_THROWS_AS((void)net.forward(x), std::invalid_argument);
}

TEST_CASE("forward_sparse skips zero inputs on the reference backend, to forward's bits (M5.125)") {
    const std::array<std::size_t, 3> sizes{300, 24, 5};
    Mlp net(sizes, Activation::Tanh, 125);
    REQUIRE(net.first_layer_finite());
    Tensor x(Shape{3, 300});
    SplitMix64 rng(7);
    for (float& v : x.data()) {
        const float u = rng.uniform();
        v = u < 0.9F ? 0.0F : 1.0F;  // binary hashed features, mostly zero
    }
    const Tensor dense = net.forward(x);
    CHECK(bit_equal(net.forward_sparse(x), dense));
    {
        const avx2::ForceReference force;
        CHECK(bit_equal(net.forward(x), dense));
        CHECK(bit_equal(net.forward_sparse(x), dense));
    }

    net.mutable_layers()[0].w.data()[17] = std::numeric_limits<float>::infinity();
    CHECK_FALSE(net.first_layer_finite());
    net.mutable_layers()[0].w.data()[17] = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(net.first_layer_finite());
    net.mutable_layers()[1].w.data()[0] = std::numeric_limits<float>::infinity();  // later layers don't count
    net.mutable_layers()[0].w.data()[17] = 0.5F;
    CHECK(net.first_layer_finite());
}

TEST_CASE("train_step_sparse trains to train_step's bits on sparse inputs, on both backends (M5.127)") {
    const std::array<std::size_t, 3> sizes{300, 24, 5};
    Tensor x(Shape{12, 300});
    SplitMix64 rng(127);
    for (float& v : x.data()) {
        v = rng.uniform() < 0.9F ? 0.0F : 1.0F;
    }
    std::array<std::size_t, 12> labels{};
    for (std::size_t i = 0; i < labels.size(); ++i) {
        labels.at(i) = i % 5;
    }
    const auto trained = [&](bool sparse) {
        Mlp net(sizes, Activation::Tanh, 127);
        for (int step = 0; step < 40; ++step) {
            const float a = sparse ? net.train_step_sparse(x, labels, 0.3F) : net.train_step(x, labels, 0.3F);
            CHECK(std::isfinite(a));
        }
        return net.param_hash();
    };
    const std::uint64_t dense = trained(false);
    CHECK(trained(true) == dense);
    {
        const avx2::ForceReference force;
        CHECK(trained(false) == dense);
        CHECK(trained(true) == dense);
    }

    // A non-finite first-layer weight makes it fall back to train_step, NaNs and all.
    Mlp a(sizes, Activation::Tanh, 1);
    Mlp b(sizes, Activation::Tanh, 1);
    a.mutable_layers()[0].w.data()[3] = std::numeric_limits<float>::infinity();
    b.mutable_layers()[0].w.data()[3] = std::numeric_limits<float>::infinity();
    (void)a.train_step(x, labels, 0.3F);
    (void)b.train_step_sparse(x, labels, 0.3F);
    CHECK(a.param_hash() == b.param_hash());
}

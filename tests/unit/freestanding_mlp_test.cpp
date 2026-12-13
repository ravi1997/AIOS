#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/freestanding/mlp.hpp"
#include "aios/nn/mlp.hpp"
#include "aios/nn/reduce.hpp"
#include "aios/nn/rng.hpp"
#include "aios/nn/tensor.hpp"

using namespace aios::nn;

static_assert(fs::kLanes == kReduceLanes && fs::kBlock == kReduceBlock);

namespace {

std::vector<fs::DenseRef> refs(const Mlp& net) {
    std::vector<fs::DenseRef> out;
    for (const Dense& d : net.layers()) {
        out.push_back({.w = d.w.data().data(), .b = d.b.data().data(), .in = d.w.shape()[0], .out = d.w.shape()[1]});
    }
    return out;
}

Tensor random_row(std::size_t n, std::uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor t(Shape{1, n});
    for (float& v : t.data()) {
        v = (rng.uniform() * 4.0F) - 2.0F;
    }
    return t;
}

bool same_bits(const Tensor& logits, const std::vector<float>& fs_logits) {
    bool ok = logits.numel() == fs_logits.size();
    for (std::size_t i = 0; ok && i < fs_logits.size(); ++i) {
        ok = std::bit_cast<std::uint32_t>(logits.data()[i]) == std::bit_cast<std::uint32_t>(fs_logits[i]);
    }
    return ok;
}

}  // namespace

TEST_CASE("freestanding MLP inference matches Mlp::forward bit for bit") {
    const std::array<std::array<std::size_t, 4>, 3> shapes{{{37, 20, 9, 5}, {128, 16, 16, 5}, {5000, 8, 3, 2}}};
    for (const auto& sizes : shapes) {
        for (const Activation act : {Activation::Tanh, Activation::Relu}) {
            CAPTURE(sizes[0]);
            const Mlp net(sizes, act, sizes[0] + 3);
            const std::vector<fs::DenseRef> layers = refs(net);
            std::vector<float> scratch(fs::mlp_scratch_floats(layers.data(), layers.size()));
            for (std::uint64_t seed = 1; seed <= 4; ++seed) {
                Tensor x = random_row(sizes[0], seed);
                if (seed == 4) {
                    x.data()[sizes[0] / 2] = std::numeric_limits<float>::quiet_NaN();
                }
                std::vector<float> logits(sizes[3]);
                REQUIRE(fs::mlp_forward(layers.data(), layers.size(),
                                        act == Activation::Tanh ? fs::Act::Tanh : fs::Act::Relu, x.data().data(),
                                        scratch.data(), scratch.size(), logits.data()));
                CHECK(same_bits(net.forward(x), logits));
            }
        }
    }
}

TEST_CASE("freestanding MLP refuses mismatched layers and short scratch, writing nothing") {
    const std::array<std::size_t, 3> sizes{8, 6, 3};
    const Mlp net(sizes, Activation::Tanh, 1);
    std::vector<fs::DenseRef> layers = refs(net);
    const std::vector<float> x(8, 0.5F);
    std::vector<float> scratch(fs::mlp_scratch_floats(layers.data(), layers.size()));
    CHECK(scratch.size() == 12);
    std::vector<float> logits(3, 7.0F);
    CHECK_FALSE(
        fs::mlp_forward(layers.data(), 0, fs::Act::Tanh, x.data(), scratch.data(), scratch.size(), logits.data()));
    CHECK_FALSE(fs::mlp_forward(layers.data(), layers.size(), fs::Act::Tanh, x.data(), scratch.data(),
                                scratch.size() - 1, logits.data()));
    layers[1].in = 5;
    CHECK_FALSE(fs::mlp_forward(layers.data(), layers.size(), fs::Act::Tanh, x.data(), scratch.data(), scratch.size(),
                                logits.data()));
    CHECK(logits == std::vector<float>(3, 7.0F));

    const std::array<float, 4> v{1.0F, 3.0F, 3.0F, std::numeric_limits<float>::quiet_NaN()};
    CHECK(fs::argmax(v.data(), v.size()) == 1);
}

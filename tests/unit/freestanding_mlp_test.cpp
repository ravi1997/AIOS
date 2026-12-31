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

TEST_CASE("fs::matvec lives beside mlp_forward and matches the scalar canonical dot per column (M5.104)") {
    // mlp_forward multiplies through the four-column fs::matvec of M5.79, so it must be reachable from
    // mlp.hpp alone (the intent and slot services include no transformer header).
    for (const auto& [k, n] : std::array<std::array<std::size_t, 2>, 4>{{{37, 7}, {128, 16}, {5000, 5}, {3, 1}}}) {
        CAPTURE(k);
        const Tensor x = random_row(k, k + 1);
        const Tensor w = random_row(k * n, n + 7);
        std::vector<float> out(n);
        fs::matvec(x.data().data(), k, w.data().data(), n, out.data());
        for (std::size_t j = 0; j < n; ++j) {
            const float want = fs::dot_strided_scalar(x.data().data(), 1, w.data().data() + j, n, k);
            CHECK(std::bit_cast<std::uint32_t>(out[j]) == std::bit_cast<std::uint32_t>(want));
        }
    }
}

TEST_CASE("fs::matvec_rows over the nonzero rows equals fs::matvec bit for bit (M5.121)") {
    // Rows not listed are +-0 in x; every listed term keeps its block and lane, and a lane is a sum
    // from +0 that never turns -0, so the skipped 0 * w (finite w) change nothing.
    for (const auto& [k, n] :
         std::array<std::array<std::size_t, 2>, 6>{{{201, 24}, {37, 7}, {5000, 5}, {9000, 6}, {3, 1}, {16, 4}}}) {
        CAPTURE(k);
        CAPTURE(n);
        Tensor x = random_row(k, k + 3);
        const Tensor w = random_row(k * n, n + 11);
        std::vector<std::uint16_t> rows;
        for (std::size_t i = 0; i < k; ++i) {
            if (i % 7 == 0 || i == 4100) {
                rows.push_back(static_cast<std::uint16_t>(i));
            } else {
                x.data()[i] = i % 2 == 0 ? 0.0F : -0.0F;
            }
        }
        std::vector<float> want(n);
        std::vector<float> got(n);
        fs::matvec(x.data().data(), k, w.data().data(), n, want.data());
        fs::matvec_rows(x.data().data(), rows.data(), rows.size(), w.data().data(), n, got.data());
        for (std::size_t j = 0; j < n; ++j) {
            CAPTURE(j);
            CHECK(std::bit_cast<std::uint32_t>(got[j]) == std::bit_cast<std::uint32_t>(want[j]));
        }
    }
    // No rows: +0 in every column, as matvec gives an all-zero row.
    const Tensor w = random_row(20 * 5, 5);
    std::array<float, 5> got{};
    fs::matvec_rows(nullptr, nullptr, 0, w.data().data(), got.size(), got.data());
    for (const float v : got) {
        CHECK(std::bit_cast<std::uint32_t>(v) == 0U);
    }
}

TEST_CASE("fs::matvec_rows' one-pass widths 16, 24 and 32 equal fs::matvec bit for bit (M5.128)") {
    // Those widths read each listed row once for every column group; the lanes, order and fold stay
    // matvec's, across block boundaries too.
    for (const std::size_t n : std::array<std::size_t, 3>{16, 24, 32}) {
        for (const std::size_t k : std::array<std::size_t, 2>{40, 9000}) {
            CAPTURE(n);
            CAPTURE(k);
            Tensor x = random_row(k, k + n);
            const Tensor w = random_row(k * n, n + 5);
            std::vector<std::uint16_t> rows;
            for (std::size_t i = 0; i < k; ++i) {
                if (i % 5 == 1 || i == 4095 || i == 4096) {
                    rows.push_back(static_cast<std::uint16_t>(i));
                } else {
                    x.data()[i] = i % 2 == 0 ? 0.0F : -0.0F;
                }
            }
            std::vector<float> want(n);
            std::vector<float> got(n);
            fs::matvec(x.data().data(), k, w.data().data(), n, want.data());
            fs::matvec_rows(x.data().data(), rows.data(), rows.size(), w.data().data(), n, got.data());
            for (std::size_t j = 0; j < n; ++j) {
                CAPTURE(j);
                CHECK(std::bit_cast<std::uint32_t>(got[j]) == std::bit_cast<std::uint32_t>(want[j]));
            }
            std::vector<float> none(n, 1.0F);
            fs::matvec_rows(nullptr, nullptr, 0, w.data().data(), n, none.data());
            for (const float v : none) {
                CHECK(std::bit_cast<std::uint32_t>(v) == 0U);
            }
        }
    }
}

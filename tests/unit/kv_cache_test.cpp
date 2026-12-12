#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/tensor.hpp"
#include "aios/nn/transformer.hpp"

using aios::nn::KvCache;
using aios::nn::Tensor;
using aios::nn::TinyTransformer;
using aios::nn::TransformerConfig;

namespace {

constexpr TransformerConfig kConfig{.vocab = 32, .d_model = 16, .n_heads = 4, .d_ff = 32, .n_layers = 2, .max_seq = 24};

bool same_bits(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

}  // namespace

TEST_CASE("incremental decoding matches full recomputation bit for bit") {
    const TinyTransformer model(kConfig, 3);
    const std::array<std::uint32_t, 10> tokens{5, 17, 3, 3, 30, 0, 12, 9, 9, 1};
    const Tensor full = model.forward(tokens);
    KvCache cache = model.make_cache();
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const Tensor row = model.step(cache, tokens.at(i));
        REQUIRE(row.shape().rank() == 2);
        REQUIRE(row.shape()[0] == 1);
        REQUIRE(row.shape()[1] == kConfig.vocab);
        for (std::size_t c = 0; c < kConfig.vocab; ++c) {
            REQUIRE(same_bits(row.at(0, c), full.at(i, c)));
        }
    }
    CHECK(cache.size() == tokens.size());
}

TEST_CASE("cached generation produces the same tokens as full recomputation") {
    const TinyTransformer model(kConfig, 5);
    const std::array<std::uint32_t, 3> prompt{1, 2, 3};
    CHECK(model.generate_cached(prompt, 12) == model.generate(prompt, 12));
    CHECK(model.generate_cached(prompt, 100) == model.generate(prompt, 100));
}

TEST_CASE("the cache has a fixed memory budget and refuses to grow past it") {
    const TinyTransformer model(kConfig, 1);
    KvCache cache = model.make_cache();
    // K and V, every layer, max_seq rows of d_model floats, allocated up front.
    CHECK(cache.bytes() == 2 * kConfig.n_layers * kConfig.max_seq * kConfig.d_model * sizeof(float));
    CHECK(cache.capacity() == kConfig.max_seq);
    for (std::size_t i = 0; i < kConfig.max_seq; ++i) {
        (void)model.step(cache, 1);
    }
    CHECK(cache.bytes() == 2 * kConfig.n_layers * kConfig.max_seq * kConfig.d_model * sizeof(float));
    CHECK_THROWS_AS((void)model.step(cache, 1), std::length_error);
    cache.clear();
    CHECK(cache.size() == 0);
    CHECK_NOTHROW((void)model.step(cache, 1));
}

TEST_CASE("a cache from another model shape and bad tokens are rejected") {
    const TinyTransformer model(kConfig, 1);
    TransformerConfig other = kConfig;
    other.n_layers = 1;
    KvCache foreign = TinyTransformer(other, 1).make_cache();
    CHECK_THROWS_AS((void)model.step(foreign, 1), std::invalid_argument);
    KvCache cache = model.make_cache();
    CHECK_THROWS_AS((void)model.step(cache, 32), std::invalid_argument);
    CHECK(cache.size() == 0);  // a rejected token leaves the cache untouched
}

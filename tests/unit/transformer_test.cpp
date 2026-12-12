#include "aios/nn/transformer.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/tensor.hpp"

using aios::nn::Tensor;
using aios::nn::TinyTransformer;
using aios::nn::TransformerConfig;

namespace {

constexpr TransformerConfig kConfig{.vocab = 32, .d_model = 16, .n_heads = 4, .d_ff = 32, .n_layers = 2, .max_seq = 24};

std::uint64_t fnv(std::span<const float> xs) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const float v : xs) {
        auto bits = std::bit_cast<std::uint32_t>(v);
        for (int i = 0; i < 4; ++i) {
            h ^= bits & 0xffU;
            h *= 0x100000001b3ULL;
            bits >>= 8U;
        }
    }
    return h;
}

}  // namespace

TEST_CASE("forward gives one row of vocabulary logits per token") {
    const TinyTransformer model(kConfig, 1);
    const std::array<std::uint32_t, 5> tokens{3, 1, 4, 1, 5};
    const Tensor logits = model.forward(tokens);
    CHECK(logits.shape().rank() == 2);
    CHECK(logits.shape()[0] == 5);
    CHECK(logits.shape()[1] == kConfig.vocab);
}

TEST_CASE("the model is causal: appending tokens leaves earlier logits bit-identical") {
    const TinyTransformer model(kConfig, 2);
    const std::array<std::uint32_t, 4> prefix{7, 8, 9, 10};
    const std::array<std::uint32_t, 7> longer{7, 8, 9, 10, 2, 30, 0};
    const Tensor a = model.forward(prefix);
    const Tensor b = model.forward(longer);
    for (std::size_t r = 0; r < prefix.size(); ++r) {
        for (std::size_t c = 0; c < kConfig.vocab; ++c) {
            REQUIRE(std::bit_cast<std::uint32_t>(a.at(r, c)) == std::bit_cast<std::uint32_t>(b.at(r, c)));
        }
    }
}

TEST_CASE("weights and logits are a pure function of the seed") {
    const TinyTransformer a(kConfig, 9);
    const TinyTransformer b(kConfig, 9);
    const TinyTransformer c(kConfig, 10);
    const std::array<std::uint32_t, 3> tokens{1, 2, 3};
    CHECK(aios::nn::bit_equal(a.forward(tokens), b.forward(tokens)));
    CHECK_FALSE(aios::nn::bit_equal(a.forward(tokens), c.forward(tokens)));
}

TEST_CASE("greedy generation is deterministic and pinned") {
    const TinyTransformer model(kConfig, 5);
    const std::array<std::uint32_t, 3> prompt{1, 2, 3};
    const std::vector<std::uint32_t> out = model.generate(prompt, 12);
    CHECK(out.size() == 15);
    CHECK(out == model.generate(prompt, 12));
    for (const auto t : out) {
        CHECK(t < kConfig.vocab);
    }
    // Golden values: a change here means the numerics changed and replay of old traces breaks.
    const std::array<std::uint32_t, 2> probe{4, 2};
    std::uint64_t token_hash = 0;
    for (const auto t : out) {
        token_hash = (token_hash * 31U) + t;
    }
    CHECK(fnv(model.forward(probe).data()) == 0xc4e2e4baca75c001ULL);
    CHECK(token_hash == 14942297822348884053ULL);
}

TEST_CASE("bad configurations and inputs are rejected") {
    CHECK_THROWS_AS(
        TinyTransformer(
            TransformerConfig{.vocab = 8, .d_model = 10, .n_heads = 4, .d_ff = 8, .n_layers = 1, .max_seq = 4}, 1),
        std::invalid_argument);
    const TinyTransformer model(kConfig, 1);
    const std::array<std::uint32_t, 1> bad_token{32};
    CHECK_THROWS_AS((void)model.forward(bad_token), std::invalid_argument);
    const std::vector<std::uint32_t> too_long(kConfig.max_seq + 1, 0);
    CHECK_THROWS_AS((void)model.forward(too_long), std::invalid_argument);
    CHECK_THROWS_AS((void)model.forward(std::span<const std::uint32_t>{}), std::invalid_argument);
    const std::array<std::uint32_t, 2> prompt{1, 2};
    CHECK(model.generate(prompt, 100).size() == kConfig.max_seq);  // stops at the context limit
    // generate validates the prompt whether or not any decoding step runs.
    CHECK_THROWS_AS((void)model.generate(too_long, 1), std::invalid_argument);
    CHECK_THROWS_AS((void)model.generate(bad_token, 0), std::invalid_argument);
    CHECK_THROWS_AS((void)model.generate(std::span<const std::uint32_t>{}, 0), std::invalid_argument);
    std::vector<std::uint32_t> full_with_bad(kConfig.max_seq, 0);
    full_with_bad.back() = 32;
    CHECK_THROWS_AS((void)model.generate(full_with_bad, 3), std::invalid_argument);
}

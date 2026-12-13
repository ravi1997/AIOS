#include "aios/nn/sampling.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/rng.hpp"
#include "aios/nn/transformer.hpp"

using aios::nn::SamplingConfig;
using aios::nn::SplitMix64;

namespace {

constexpr aios::nn::TransformerConfig kConfig{
    .vocab = 24, .d_model = 8, .n_heads = 2, .d_ff = 16, .n_layers = 1, .max_seq = 20};

}  // namespace

TEST_CASE("temperature 0 and top_k 1 are greedy and draw no random numbers") {
    const aios::nn::TinyTransformer model(kConfig, 5);
    const std::array<std::uint32_t, 3> prompt{2, 9, 4};
    CHECK(aios::nn::generate_sampled(model, prompt, 10, SamplingConfig{.temperature = 0.0F}, 1) ==
          model.generate(prompt, 10));
    CHECK(aios::nn::generate_sampled(model, prompt, 10, SamplingConfig{.temperature = 5.0F, .top_k = 1}, 2) ==
          model.generate(prompt, 10));
    SplitMix64 rng(3);
    SplitMix64 untouched(3);
    const std::array<float, 4> tie{1.0F, 3.0F, 3.0F, -2.0F};
    CHECK(aios::nn::sample(tie, SamplingConfig{.temperature = 0.0F}, rng) == 1);  // lowest id on ties
    CHECK(rng.next() == untouched.next());
}

TEST_CASE("a sampled generation replays exactly from its seed") {
    const aios::nn::TinyTransformer model(kConfig, 6);
    const std::array<std::uint32_t, 2> prompt{1, 7};
    const SamplingConfig hot{.temperature = 1.5F, .top_k = 0};
    const auto a = aios::nn::generate_sampled(model, prompt, 15, hot, 42);
    CHECK(aios::nn::generate_sampled(model, prompt, 15, hot, 42) == a);
    CHECK(a.size() == 17);
    bool differs = false;
    for (std::uint64_t seed = 43; seed < 48 && !differs; ++seed) {
        differs = aios::nn::generate_sampled(model, prompt, 15, hot, seed) != a;
    }
    CHECK(differs);
}

TEST_CASE("draws follow softmax(logits / temperature) and stay inside the top k") {
    SplitMix64 rng(9);
    const std::array<float, 3> logits{0.0F, std::log(3.0F), -50.0F};
    std::array<std::size_t, 3> seen{};
    constexpr std::size_t kDraws = 20000;
    for (std::size_t i = 0; i < kDraws; ++i) {
        ++seen.at(aios::nn::sample(logits, SamplingConfig{}, rng));
    }
    const double p1 = static_cast<double>(seen[1]) / kDraws;
    CHECK(p1 == doctest::Approx(0.75).epsilon(0.02));
    CHECK(seen[2] == 0);

    std::array<std::size_t, 3> hot{};  // temperature 2 flattens: p1 = sqrt(3) / (1 + sqrt(3))
    for (std::size_t i = 0; i < kDraws; ++i) {
        ++hot.at(aios::nn::sample(std::span(logits).first(2), SamplingConfig{.temperature = 2.0F}, rng));
    }
    CHECK(static_cast<double>(hot[1]) / kDraws ==
          doctest::Approx(std::sqrt(3.0) / (1.0 + std::sqrt(3.0))).epsilon(0.02));

    const std::array<float, 5> five{4.0F, 0.0F, 3.9F, 3.8F, 0.1F};
    for (std::size_t i = 0; i < 2000; ++i) {
        const std::uint32_t t = aios::nn::sample(five, SamplingConfig{.temperature = 10.0F, .top_k = 2}, rng);
        CHECK((t == 0 || t == 2));
    }
}

TEST_CASE("bad settings and NaN logits are refused; infinities are handled") {
    SplitMix64 rng(1);
    const std::array<float, 2> ok{0.0F, 1.0F};
    CHECK_THROWS_AS((void)aios::nn::sample(std::span<const float>{}, SamplingConfig{}, rng), std::invalid_argument);
    CHECK_THROWS_AS((void)aios::nn::sample(ok, SamplingConfig{.temperature = -1.0F}, rng), std::invalid_argument);
    CHECK_THROWS_AS(
        (void)aios::nn::sample(ok, SamplingConfig{.temperature = std::numeric_limits<float>::infinity()}, rng),
        std::invalid_argument);
    const std::array<float, 2> nan{0.0F, std::numeric_limits<float>::quiet_NaN()};
    CHECK_THROWS_AS((void)aios::nn::sample(nan, SamplingConfig{}, rng), std::domain_error);
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const std::array<float, 3> pos_inf{1.0F, kInf, kInf};
    CHECK(aios::nn::sample(pos_inf, SamplingConfig{}, rng) == 1);
    const std::array<float, 3> neg_inf{-kInf, -kInf, -kInf};
    CHECK(aios::nn::sample(neg_inf, SamplingConfig{}, rng) == 0);

    const aios::nn::TinyTransformer model(kConfig, 7);
    const std::array<std::uint32_t, 1> bad{24};
    CHECK_THROWS_AS((void)aios::nn::generate_sampled(model, bad, 0, SamplingConfig{}, 1), std::invalid_argument);
    // The prompt is validated even when it leaves no room to generate, like generate().
    std::vector<std::uint32_t> full(kConfig.max_seq, 1);
    full.back() = 24;  // out of range
    CHECK_THROWS_AS((void)aios::nn::generate_sampled(model, full, 1, SamplingConfig{}, 1), std::invalid_argument);
    const std::vector<std::uint32_t> too_long(kConfig.max_seq + 1, 1);
    CHECK_THROWS_AS((void)aios::nn::generate_sampled(model, too_long, 1, SamplingConfig{}, 1), std::invalid_argument);
    full.back() = 2;
    CHECK(aios::nn::generate_sampled(model, full, 3, SamplingConfig{}, 1) == full);  // valid and full: unchanged
}

TEST_CASE("extreme logits and temperatures do not overflow before the exponential") {
    // (-FLT_MAX - FLT_MAX) overflows in float, but divided by T = FLT_MAX it is -2: p0 = e^-2 / (1 + e^-2).
    constexpr float kMax = std::numeric_limits<float>::max();
    const std::array<float, 2> logits{-kMax, kMax};
    SplitMix64 rng(17);
    std::size_t zeros = 0;
    constexpr std::size_t kDraws = 20000;
    for (std::size_t i = 0; i < kDraws; ++i) {
        zeros += aios::nn::sample(logits, SamplingConfig{.temperature = kMax}, rng) == 0 ? 1U : 0U;
    }
    const double expect = std::exp(-2.0) / (1.0 + std::exp(-2.0));
    CHECK(static_cast<double>(zeros) / kDraws == doctest::Approx(expect).epsilon(0.05));
}

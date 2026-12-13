#include "aios/nn/trainer.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/model_file.hpp"
#include "aios/nn/transformer.hpp"

using aios::nn::AdamConfig;
using aios::nn::TinyTransformer;
using aios::nn::Trainer;
using aios::nn::TransformerConfig;

namespace {

constexpr std::string_view kAlphabet = "\n -./abcdefghiklmnoprstuvwy";
constexpr std::string_view kCorpus =
    "ls -la\ncd ..\ngit status\nmake test\nls -la\ncd src\ngit log\nmake test\ncd ..\ngit status\n";
constexpr TransformerConfig kConfig{
    .vocab = kAlphabet.size(), .d_model = 16, .n_heads = 2, .d_ff = 32, .n_layers = 1, .max_seq = 16};

std::vector<std::uint32_t> encode(std::string_view text) {
    std::vector<std::uint32_t> out;
    for (const char c : text) {
        const auto at = kAlphabet.find(c);
        REQUIRE(at != std::string_view::npos);
        out.push_back(static_cast<std::uint32_t>(at));
    }
    return out;
}

std::string decode(const std::vector<std::uint32_t>& ids) {
    std::string out;
    for (const std::uint32_t id : ids) {
        out.push_back(kAlphabet.at(id));
    }
    return out;
}

float mean(const std::vector<float>& v, std::size_t first, std::size_t n) {
    float s = 0.0F;
    for (std::size_t i = first; i < first + n; ++i) {
        s += v[i];
    }
    return s / static_cast<float>(n);
}

}  // namespace

TEST_CASE("training learns a small command corpus") {
    TinyTransformer model(kConfig, 1);
    Trainer trainer(model, AdamConfig{});
    const std::vector<std::uint32_t> stream = encode(kCorpus);
    const std::vector<float> losses = aios::nn::train_language_model(trainer, stream, 12, 400);
    CHECK(trainer.steps() == 400);
    CHECK(mean(losses, 380, 20) < 0.25F * losses.front());
    // The corpus always follows "make" with " test\n".
    const std::vector<std::uint32_t> prompt = encode("\nmake");
    CHECK(decode(model.generate(prompt, 6)) == "\nmake test\n");
}

TEST_CASE("training is deterministic: the trained file's hash is pinned") {
    TinyTransformer model(kConfig, 1);
    Trainer trainer(model, AdamConfig{});
    (void)aios::nn::train_language_model(trainer, encode(kCorpus), 12, 50);
    const std::uint64_t hash = aios::nn::model_file_hash(aios::nn::save_model(model));
    // Identical under GCC -O3, Clang -O0 and GCC -march=x86-64-v3; re-pin only if all three agree.
    CHECK(hash == 11236925843084136218ULL);
    TinyTransformer again(kConfig, 1);
    Trainer second(again, AdamConfig{});
    (void)aios::nn::train_language_model(second, encode(kCorpus), 12, 50);
    CHECK(aios::nn::model_file_hash(aios::nn::save_model(again)) == hash);
}

TEST_CASE("a training step retires KV caches and refuses bad settings and non-finite losses") {
    TinyTransformer model(kConfig, 2);
    auto cache = model.make_cache();
    (void)model.step(cache, 1);
    Trainer trainer(model, AdamConfig{});
    const std::array<std::uint32_t, 3> tokens{1, 2, 3};
    (void)trainer.step(std::span(tokens).first(2), std::span(tokens).subspan(1));
    CHECK_THROWS_AS((void)model.step(cache, 2), std::invalid_argument);  // weights changed under the cache

    CHECK_THROWS_AS(Trainer(model, AdamConfig{.lr = 0.0F}), std::invalid_argument);
    CHECK_THROWS_AS(Trainer(model, AdamConfig{.beta1 = 1.0F}), std::invalid_argument);
    CHECK_THROWS_AS(Trainer(model, AdamConfig{.eps = -1.0F}), std::invalid_argument);
    const std::vector<std::uint32_t> one{1};
    CHECK_THROWS_AS((void)aios::nn::train_language_model(trainer, one, 1, 1), std::invalid_argument);

    Trainer wild(model, AdamConfig{.lr = 1e30F});
    (void)wild.step(std::span(tokens).first(2), std::span(tokens).subspan(1));  // weights blow up
    const auto before = aios::nn::save_model(model);
    CHECK_THROWS_AS((void)wild.step(std::span(tokens).first(2), std::span(tokens).subspan(1)), std::domain_error);
    CHECK(aios::nn::save_model(model) == before);
}

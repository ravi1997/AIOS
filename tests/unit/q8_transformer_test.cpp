#include "aios/nn/q8_transformer.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/tensor.hpp"
#include "aios/nn/transformer.hpp"

using aios::nn::GgufModelError;
using aios::nn::GgufWeights;
using aios::nn::TinyTransformer;
using aios::nn::TransformerConfig;

namespace {

constexpr TransformerConfig kConfig{.vocab = 40, .d_model = 32, .n_heads = 4, .d_ff = 64, .n_layers = 2, .max_seq = 16};

}  // namespace

TEST_CASE("a Q8_0 model computes exactly what its dequantised twin computes") {
    const std::vector<std::uint8_t> gguf = aios::nn::save_gguf(TinyTransformer(kConfig, 21), GgufWeights::Q8_0);
    const auto q8 = aios::nn::load_gguf_q8_transformer(gguf);
    const auto dense = aios::nn::load_gguf_transformer(gguf);
    REQUIRE(q8.has_value());
    REQUIRE(dense.has_value());

    const std::array<std::uint32_t, 7> tokens{3, 39, 0, 17, 17, 8, 25};
    CHECK(aios::nn::bit_equal(q8->forward(tokens),
                              dense->forward(tokens)));      // NOLINT(bugprone-unchecked-optional-access)
    CHECK(q8->generate(std::span(tokens).first(2), 10) ==    // NOLINT(bugprone-unchecked-optional-access)
          dense->generate(std::span(tokens).first(2), 10));  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(q8->config().d_ff == kConfig.d_ff);                // NOLINT(bugprone-unchecked-optional-access)
}

TEST_CASE("Q8_0 weights take well under half the memory of F32") {
    const TinyTransformer model(kConfig, 4);
    std::size_t f32 = 0;
    for (const aios::nn::Tensor* t : model.parameters()) {
        f32 += 4 * t->numel();
    }
    const auto q8 = aios::nn::load_gguf_q8_transformer(aios::nn::save_gguf(model, GgufWeights::Q8_0));
    REQUIRE(q8.has_value());
    CHECK(q8->weight_bytes() < f32 / 2);  // NOLINT(bugprone-unchecked-optional-access)
    // Embeddings stay F32: vocab*d + max_seq*d floats, plus gains, plus 34 bytes per 32 matrix weights.
    const std::size_t d = kConfig.d_model;
    const std::size_t dense = 4 * ((kConfig.vocab * d) + (kConfig.max_seq * d) + ((2 * kConfig.n_layers) + 1) * d);
    const std::size_t matrices = (kConfig.n_layers * ((4 * d * d) + (2 * d * kConfig.d_ff))) + (d * kConfig.vocab);
    CHECK(q8->weight_bytes() == dense + (matrices / 32 * 34));  // NOLINT(bugprone-unchecked-optional-access)
}

TEST_CASE("the Q8_0 loader refuses F32 matrices and keeps the shared checks and token rules") {
    const TinyTransformer model(kConfig, 5);
    CHECK(aios::nn::load_gguf_q8_transformer(aios::nn::save_gguf(model)).error() == GgufModelError::WrongTensorType);
    CHECK(aios::nn::load_gguf_q8_transformer(std::vector<std::uint8_t>{0}).error() == GgufModelError::Malformed);

    const auto q8 = aios::nn::load_gguf_q8_transformer(aios::nn::save_gguf(model, GgufWeights::Q8_0));
    REQUIRE(q8.has_value());
    const std::array<std::uint32_t, 1> bad{40};
    CHECK_THROWS_AS((void)q8->forward(bad), std::invalid_argument);                               // NOLINT
    CHECK_THROWS_AS((void)q8->forward(std::span<const std::uint32_t>{}), std::invalid_argument);  // NOLINT
    CHECK_THROWS_AS((void)q8->generate(bad, 0), std::invalid_argument);                           // NOLINT
}

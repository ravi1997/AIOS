#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/gguf.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/q4.hpp"
#include "aios/nn/q8_transformer.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/tensor.hpp"
#include "aios/nn/transformer.hpp"

using namespace aios::nn;

namespace {

constexpr TransformerConfig kConfig{.vocab = 40, .d_model = 32, .n_heads = 4, .d_ff = 64, .n_layers = 2, .max_seq = 16};

}  // namespace

TEST_CASE("save_gguf writes Q4_0 matrices that read back as the quantiser's blocks (M5.30b)") {
    const TinyTransformer model(kConfig, 31);
    const std::vector<std::uint8_t> gguf = save_gguf(model, GgufWeights::Q4_0);
    const auto file = parse_gguf(gguf);
    REQUIRE(file.has_value());
    const auto wq = read_q4_0_tensor(*file, gguf, "blk.0.attn_q.weight");  // NOLINT(bugprone-unchecked-optional-access)
    REQUIRE(wq.has_value());
    // The layer's [in, out] matrix is stored one output per row, so it was transposed before quantising.
    const Q4Matrix expected = quantize_q4_0(*ref::transpose(*model.parameters()[3]));
    CHECK(wq->rows == expected.rows);                                    // NOLINT(bugprone-unchecked-optional-access)
    CHECK(wq->scales == expected.scales);                                // NOLINT(bugprone-unchecked-optional-access)
    CHECK(wq->quants == expected.quants);                                // NOLINT(bugprone-unchecked-optional-access)
    CHECK(read_q4_0_tensor(*file, gguf, "token_embd.weight").error() ==  // NOLINT(bugprone-unchecked-optional-access)
          GgufError::UnsupportedTensorType);
    CHECK(read_q4_0_tensor(*file, gguf, "nope").error() ==  // NOLINT(bugprone-unchecked-optional-access)
          GgufError::NoSuchTensor);
}

TEST_CASE("a Q4_0 model computes exactly what its dequantised twin computes, cached or not") {
    const std::vector<std::uint8_t> gguf = save_gguf(TinyTransformer(kConfig, 32), GgufWeights::Q4_0);
    const auto q4 = load_gguf_q4_transformer(gguf);
    const auto dense = load_gguf_transformer(gguf);
    REQUIRE(q4.has_value());
    REQUIRE(dense.has_value());
    const std::array<std::uint32_t, 7> tokens{3, 39, 0, 17, 17, 8, 25};
    CHECK(bit_equal(q4->forward(tokens), dense->forward(tokens)));  // NOLINT(bugprone-unchecked-optional-access)
    const auto prompt = std::span(tokens).first(2);
    CHECK(q4->generate(prompt, 10) == dense->generate(prompt, 10));      // NOLINT(bugprone-unchecked-optional-access)
    CHECK(q4->generate_cached(prompt, 10) == q4->generate(prompt, 10));  // NOLINT(bugprone-unchecked-optional-access)
}

TEST_CASE("Q4_0 weights take about an eighth of F32 per matrix weight, and the loaders keep their types apart") {
    const TinyTransformer model(kConfig, 33);
    const auto q4 = load_gguf_q4_transformer(save_gguf(model, GgufWeights::Q4_0));
    REQUIRE(q4.has_value());
    const std::size_t d = kConfig.d_model;
    const std::size_t dense = 4 * ((kConfig.vocab * d) + (kConfig.max_seq * d) + ((2 * kConfig.n_layers) + 1) * d);
    const std::size_t matrices = (kConfig.n_layers * ((4 * d * d) + (2 * d * kConfig.d_ff))) + (d * kConfig.vocab);
    CHECK(q4->weight_bytes() == dense + (matrices / 32 * 18));  // NOLINT(bugprone-unchecked-optional-access)

    CHECK(load_gguf_q4_transformer(save_gguf(model)).error() == GgufModelError::WrongTensorType);
    CHECK(load_gguf_q4_transformer(save_gguf(model, GgufWeights::Q8_0)).error() == GgufModelError::WrongTensorType);
    CHECK(load_gguf_q8_transformer(save_gguf(model, GgufWeights::Q4_0)).error() == GgufModelError::WrongTensorType);

    // A Q8 cache does not fit a Q4 model, even one loaded from the same base weights.
    const auto q8 = load_gguf_q8_transformer(save_gguf(model, GgufWeights::Q8_0));
    REQUIRE(q8.has_value());
    KvCache cache = q8->make_cache();                                  // NOLINT(bugprone-unchecked-optional-access)
    CHECK_THROWS_AS((void)q4->step(cache, 1), std::invalid_argument);  // NOLINT(bugprone-unchecked-optional-access)
}

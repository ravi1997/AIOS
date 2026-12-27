// M5.46b: a freestanding transformer step over Q8_0 weights is the hosted Q8Transformer's, bit for bit.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/command_completer.hpp"
#include "aios/nn/freestanding/completer_model.hpp"
#include "aios/nn/freestanding/q8.hpp"
#include "aios/nn/freestanding/q8_transformer.hpp"
#include "aios/nn/freestanding/transformer.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/q8.hpp"
#include "aios/nn/q8_transformer.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/tensor.hpp"

namespace nn = aios::nn;
namespace fs = aios::nn::fs;

namespace {

/// The baked completer's weights with every matrix quantised as save_gguf(..., Q8_0) stores it:
/// the [in, out] matrix transposed to one output per row, then quantize_q8_0.
struct Q8Completer {
    std::vector<nn::Q8Matrix> matrices;  // kept alive for the refs
    std::vector<fs::Q8LayerRef> layers;
    fs::Q8TransformerRef ref{};

    explicit Q8Completer(const fs::TransformerRef& m) {
        matrices.reserve((7 * m.n_layers) + 1);
        const auto quantize = [this](const float* w, std::size_t in, std::size_t out) {
            nn::Tensor t(nn::Shape{in, out});
            for (std::size_t i = 0; i < in * out; ++i) {
                t.data()[i] = w[i];  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
            }
            matrices.push_back(nn::quantize_q8_0(nn::ref::transpose(t).value()));
            const nn::Q8Matrix& q = matrices.back();
            return fs::Q8Ref{.scales = q.scales.data(), .values = q.values.data(), .rows = q.rows, .cols = q.cols};
        };
        const std::size_t d = m.d_model;
        for (std::size_t l = 0; l < m.n_layers; ++l) {
            const fs::LayerRef& f = m.layers[l];  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
            layers.push_back({.attn_gain = f.attn_gain,
                              .wq = quantize(f.wq, d, d),
                              .wk = quantize(f.wk, d, d),
                              .wv = quantize(f.wv, d, d),
                              .wo = quantize(f.wo, d, d),
                              .mlp_gain = f.mlp_gain,
                              .w1 = quantize(f.w1, d, m.d_ff),
                              .w2 = quantize(f.w2, m.d_ff, d)});
        }
        ref = {.vocab = m.vocab,
               .d_model = d,
               .n_heads = m.n_heads,
               .d_ff = m.d_ff,
               .n_layers = m.n_layers,
               .max_seq = m.max_seq,
               .tok_emb = m.tok_emb,
               .pos_emb = m.pos_emb,
               .layers = layers.data(),
               .final_gain = m.final_gain,
               .w_out = quantize(m.w_out, d, m.vocab)};
    }
};

}  // namespace

TEST_CASE("freestanding step_q8 is the hosted Q8Transformer step, bit for bit (M5.46b)") {
    constexpr fs::TransformerRef baked = fs::completer_model();
    static_assert(baked.d_model % fs::kQ8Block == 0 && baked.d_ff % fs::kQ8Block == 0, "the completer is 32 wide");
    const Q8Completer q8(baked);
    REQUIRE(fs::q8_shapes_ok(q8.ref));
    const auto hosted = nn::load_gguf_q8_transformer(
        nn::save_gguf(nn::CommandCompleter::train_default().model(), nn::GgufWeights::Q8_0));
    REQUIRE(hosted.has_value());
    // Several sequences of the window's full length, so every position and cache length is covered.
    for (const std::uint32_t seed : {1U, 7U, 23U}) {
        CAPTURE(seed);
        nn::KvCache cache = hosted->make_cache();
        std::vector<float> kv(fs::kv_floats_q8(q8.ref));
        std::vector<float> work(fs::step_q8_floats(q8.ref));
        std::vector<float> logits(baked.vocab);
        std::uint32_t token = 0;
        for (std::size_t pos = 0; pos < baked.max_seq; ++pos) {
            CAPTURE(pos);
            const nn::Tensor want = hosted->step(cache, token);
            REQUIRE(fs::step_q8(q8.ref, kv.data(), pos, token, work.data(), logits.data()));
            for (std::size_t v = 0; v < baked.vocab; ++v) {
                REQUIRE(std::bit_cast<std::uint32_t>(logits[v]) == std::bit_cast<std::uint32_t>(want.data()[v]));
            }
            token = static_cast<std::uint32_t>((token * 31U) + seed + pos) % static_cast<std::uint32_t>(baked.vocab);
        }
    }
}

TEST_CASE("freestanding step_q8 refuses mismatched shapes before writing anything (M5.46b)") {
    constexpr fs::TransformerRef baked = fs::completer_model();
    const Q8Completer q8(baked);
    std::vector<float> kv(fs::kv_floats_q8(q8.ref), -3.0F);
    std::vector<float> work(fs::step_q8_floats(q8.ref), -5.0F);
    std::vector<float> logits(baked.vocab, -7.0F);
    const auto untouched = [&] {
        return kv == std::vector<float>(kv.size(), -3.0F) && work == std::vector<float>(work.size(), -5.0F) &&
               logits == std::vector<float>(baked.vocab, -7.0F);
    };
    std::vector<fs::Q8LayerRef> layers = q8.layers;
    fs::Q8TransformerRef bad = q8.ref;
    bad.layers = layers.data();
    layers[0].w1.cols = 31;  // a partial block
    CHECK_FALSE(fs::q8_shapes_ok(bad));
    CHECK_FALSE(fs::step_q8(bad, kv.data(), 0, 0, work.data(), logits.data()));
    CHECK(untouched());
    layers = q8.layers;
    layers[0].wo.rows = baked.d_model + 32;  // whole blocks, wrong shape
    CHECK_FALSE(fs::step_q8(bad, kv.data(), 0, 0, work.data(), logits.data()));
    bad = q8.ref;
    bad.w_out.rows = baked.vocab - 1;
    CHECK_FALSE(fs::step_q8(bad, kv.data(), 0, 0, work.data(), logits.data()));
    bad = q8.ref;
    bad.n_heads = 3;  // d_model is not a whole number of heads
    CHECK_FALSE(fs::step_q8(bad, kv.data(), 0, 0, work.data(), logits.data()));
    CHECK_FALSE(fs::step_q8(q8.ref, kv.data(), baked.max_seq, 0, work.data(), logits.data()));  // past the window
    CHECK_FALSE(fs::step_q8(q8.ref, kv.data(), 0, static_cast<std::uint32_t>(baked.vocab), work.data(),
                            logits.data()));  // token outside the vocabulary
    CHECK(untouched());
}

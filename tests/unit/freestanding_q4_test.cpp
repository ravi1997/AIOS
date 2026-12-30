// M5.72: freestanding Q4_0 is the hosted Q4_0 path, bit for bit, and runs the completer.
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/command_completer.hpp"
#include "aios/nn/eval.hpp"
#include "aios/nn/freestanding/completer_model.hpp"
#include "aios/nn/freestanding/q4.hpp"
#include "aios/nn/freestanding/q8_transformer.hpp"
#include "aios/nn/freestanding/transformer.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/q4.hpp"
#include "aios/nn/q8_transformer.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/rng.hpp"
#include "aios/nn/tensor.hpp"

namespace nn = aios::nn;
namespace fs = aios::nn::fs;

static_assert(fs::kQ4Block == nn::kQ4Block);

namespace {

fs::Q4Ref ref_of(const nn::Q4Matrix& q) {
    return {.scales = q.scales.data(), .quants = q.quants.data(), .rows = q.rows, .cols = q.cols};
}

/// The baked completer with every matrix quantised as save_gguf(..., Q4_0) stores it.
struct Q4Completer {
    std::vector<nn::Q4Matrix> matrices;
    std::vector<fs::Q4LayerRef> layers;
    fs::Q4TransformerRef ref{};

    explicit Q4Completer(const fs::TransformerRef& m) {
        matrices.reserve((7 * m.n_layers) + 1);
        const auto quantize = [this](const float* w, std::size_t in, std::size_t out) {
            nn::Tensor t(nn::Shape{in, out});
            for (std::size_t i = 0; i < in * out; ++i) {
                t.data()[i] = w[i];  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
            }
            matrices.push_back(nn::quantize_q4_0(nn::ref::transpose(t).value()));
            return ref_of(matrices.back());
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

nn::Q4Transformer hosted_q4() {
    return nn::load_gguf_q4_transformer(
               nn::save_gguf(nn::CommandCompleter::train_default().model(), nn::GgufWeights::Q4_0))
        .value();
}

}  // namespace

TEST_CASE("freestanding q4_matvec is hosted q4_matmul of one row, bit for bit (M5.72)") {
    std::uint64_t seed = 72;
    for (const auto& [rows, cols] : {std::pair<std::size_t, std::size_t>{1, 32}, {5, 64}, {17, 96}, {3, 4128}}) {
        CAPTURE(rows);
        CAPTURE(cols);
        nn::SplitMix64 rng(seed++);
        nn::Tensor w(nn::Shape{rows, cols});
        for (float& v : w.data()) {
            v = (rng.uniform() - 0.5F) * 3.0F;
        }
        const nn::Q4Matrix q = nn::quantize_q4_0(w);
        nn::Tensor x(nn::Shape{1, cols});
        for (float& v : x.data()) {
            v = rng.uniform() - 0.5F;
        }
        const nn::Tensor want = nn::q4_matmul(x, q).value();
        std::vector<float> scratch(cols);
        std::vector<float> got(rows);
        REQUIRE(fs::q4_matvec(x.data().data(), ref_of(q), scratch.data(), got.data()));
        for (std::size_t j = 0; j < rows; ++j) {
            CHECK(std::bit_cast<std::uint32_t>(got[j]) == std::bit_cast<std::uint32_t>(want.data()[j]));
        }
    }
    nn::Tensor w(nn::Shape{2, 32});
    const nn::Q4Matrix q = nn::quantize_q4_0(w);
    fs::Q4Ref partial = ref_of(q);
    partial.cols = 31;
    std::vector<float> x(32, 1.0F);
    std::vector<float> scratch(32, -7.0F);
    std::vector<float> got(2, -9.0F);
    CHECK_FALSE(fs::q4_matvec(x.data(), partial, scratch.data(), got.data()));
    CHECK(got == std::vector<float>(2, -9.0F));
}

TEST_CASE("freestanding Q4_0 step is the hosted Q4Transformer step, bit for bit (M5.72)") {
    constexpr fs::TransformerRef baked = fs::completer_model();
    const Q4Completer q4(baked);
    REQUIRE(fs::q8_shapes_ok(q4.ref));
    const nn::Q4Transformer hosted = hosted_q4();
    nn::KvCache cache = hosted.make_cache();
    std::vector<float> kv(fs::kv_floats(q4.ref));
    std::vector<float> work(fs::step_floats(q4.ref));
    std::vector<float> logits(baked.vocab);
    std::uint32_t token = 0;
    for (std::size_t pos = 0; pos < baked.max_seq; ++pos) {
        CAPTURE(pos);
        const nn::Tensor want = hosted.step(cache, token);
        REQUIRE(fs::step_q8(q4.ref, kv.data(), pos, token, work.data(), logits.data()));
        for (std::size_t v = 0; v < baked.vocab; ++v) {
            REQUIRE(std::bit_cast<std::uint32_t>(logits[v]) == std::bit_cast<std::uint32_t>(want.data()[v]));
        }
        token = static_cast<std::uint32_t>((token * 17U) + pos + 3U) % static_cast<std::uint32_t>(baked.vocab);
    }
}

TEST_CASE("the Q4_0 completer's held-out score is recorded, below the floor it needs to be served (M5.72)") {
    const Q4Completer q4(fs::completer_model());
    std::vector<float> kv(fs::kv_floats(q4.ref));
    std::vector<float> work(fs::complete_floats(q4.ref));
    const char* alphabet = static_cast<const char*>(fs::kCompleterAlphabet);
    const std::size_t alen = sizeof fs::kCompleterAlphabet - 1;
    const auto complete = [&](std::string_view prefix) -> std::optional<std::string> {
        std::string out(64, '\0');
        float confidence = 0.0F;
        const long n = fs::complete(q4.ref, alphabet, alen, prefix.data(), prefix.size(), kv.data(), work.data(),
                                    out.data(), out.size(), &confidence);
        if (n < 0) {
            return std::nullopt;
        }
        out.resize(static_cast<std::size_t>(n));
        return out;
    };
    const nn::EvalScore score = nn::evaluate_completer(complete);
    MESSAGE("Q4_0 completer held-out score: " << score.correct << "/" << score.total);
    CHECK(score.total == 21);
    CHECK(score.correct == 19);          // pinned: a change shows up here
    CHECK(score.correct < score.floor);  // so the kernel keeps serving Q8_0 (20/21)
}

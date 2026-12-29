// M5.46b: a freestanding transformer step over Q8_0 weights is the hosted Q8Transformer's, bit for bit.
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
#include "aios/nn/freestanding/complete_service.hpp"
#include "aios/nn/freestanding/completer_model.hpp"
#include "aios/nn/freestanding/completer_q8_model.hpp"
#include "aios/nn/freestanding/gguf_hash.hpp"
#include "aios/nn/freestanding/q8.hpp"
#include "aios/nn/freestanding/q8_transformer.hpp"
#include "aios/nn/freestanding/transformer.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/model_file.hpp"
#include "aios/nn/q8.hpp"
#include "aios/nn/q8_transformer.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/tensor.hpp"
#include "aios/nn/transformer.hpp"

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

TEST_CASE("the baked Q8_0 completer is save_gguf's Q8_0 quantisation of the baked completer (M5.46c1)") {
    constexpr fs::TransformerRef baked = fs::completer_model();
    constexpr fs::Q8TransformerRef q8 = fs::completer_q8_model();
    static_assert(fs::q8_shapes_ok(q8));
    const Q8Completer want(baked);
    const auto same = [](const fs::Q8Ref& got, const fs::Q8Ref& w) {
        if (got.rows != w.rows || got.cols != w.cols) {
            return false;
        }
        for (std::size_t i = 0; i < w.rows * w.cols / fs::kQ8Block; ++i) {
            if (got.scales[i] != w.scales[i]) {  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
                return false;
            }
        }
        for (std::size_t i = 0; i < w.rows * w.cols; ++i) {
            if (got.values[i] != w.values[i]) {  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
                return false;
            }
        }
        return true;
    };
    CHECK(q8.vocab == baked.vocab);
    CHECK(q8.d_model == baked.d_model);
    CHECK(q8.n_heads == baked.n_heads);
    CHECK(q8.d_ff == baked.d_ff);
    CHECK(q8.n_layers == baked.n_layers);
    CHECK(q8.max_seq == baked.max_seq);
    CHECK(q8.tok_emb == baked.tok_emb);  // embeddings and gains are shared with the F32 blob
    CHECK(q8.pos_emb == baked.pos_emb);
    CHECK(q8.final_gain == baked.final_gain);
    CHECK(same(q8.w_out, want.ref.w_out));
    for (std::size_t l = 0; l < q8.n_layers; ++l) {
        CAPTURE(l);
        const fs::Q8LayerRef& got = q8.layers[l];  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        const fs::Q8LayerRef& w = want.layers[l];
        CHECK(got.attn_gain == w.attn_gain);
        CHECK(got.mlp_gain == w.mlp_gain);
        CHECK(same(got.wq, w.wq));
        CHECK(same(got.wk, w.wk));
        CHECK(same(got.wv, w.wv));
        CHECK(same(got.wo, w.wo));
        CHECK(same(got.w1, w.w1));
        CHECK(same(got.w2, w.w2));
    }
    // It names the GGUF Q8_0 file it came from.
    CHECK(fs::kCompleterQ8FileHash ==
          nn::fnv1a64(nn::save_gguf(nn::CommandCompleter::train_default().model(), nn::GgufWeights::Q8_0)));
    CHECK(fs::kCompleterQ8FileHash != fs::kCompleterModelHash);
}

namespace {

/// Hosted greedy completion over the Q8_0 GGUF model: '\n' + prefix, then argmax tokens (lowest id on
/// ties) until '\n' or the window is full; nullopt for a character outside the alphabet.
std::optional<std::string> hosted_q8_complete(const nn::Q8Transformer& model, std::string_view prefix) {
    std::vector<std::uint32_t> prompt{0};
    for (const char c : prefix) {
        const auto at = nn::kCommandAlphabet.find(c);
        if (at == std::string_view::npos || at == 0) {
            return std::nullopt;
        }
        prompt.push_back(static_cast<std::uint32_t>(at));
    }
    const std::vector<std::uint32_t> seq = model.generate_cached(prompt, model.config().max_seq - prompt.size());
    std::string out;
    for (std::size_t i = prompt.size(); i < seq.size() && seq[i] != 0; ++i) {
        out += nn::kCommandAlphabet[seq[i]];
    }
    return out;
}

}  // namespace

TEST_CASE(
    "fs::complete over the Q8_0 completer is hosted Q8_0 greedy decoding, and scores on the held-out lines "
    "(M5.46c2)") {
    constexpr fs::Q8TransformerRef q8 = fs::completer_q8_model();
    const auto hosted = nn::load_gguf_q8_transformer(
        nn::save_gguf(nn::CommandCompleter::train_default().model(), nn::GgufWeights::Q8_0));
    REQUIRE(hosted.has_value());
    std::vector<float> kv(fs::kv_floats(q8));
    std::vector<float> work(fs::complete_floats(q8));
    const char* alphabet = static_cast<const char*>(fs::kCompleterAlphabet);
    const std::size_t alen = sizeof fs::kCompleterAlphabet - 1;
    const auto complete = [&](std::string_view prefix) -> std::optional<std::string> {
        std::string out(64, '\0');
        float confidence = 0.0F;
        const long n = fs::complete(q8, alphabet, alen, prefix.data(), prefix.size(), kv.data(), work.data(),
                                    out.data(), out.size(), &confidence);
        if (n < 0) {
            return std::nullopt;
        }
        out.resize(static_cast<std::size_t>(n));
        return out;
    };
    for (const std::string_view prefix : {"", "h", "hist", "do re", "say cancel g", "ap", "DO"}) {
        CAPTURE(prefix);
        CHECK(complete(prefix) == hosted_q8_complete(*hosted, prefix));
    }
    // top-k over Q8 runs too, and its best alternative is complete()'s answer.
    std::array<char, 3 * 24> text{};
    std::array<long, 3> lengths{};
    std::array<float, 3> confidences{};
    REQUIRE(fs::complete_k(q8, alphabet, alen, "hist", 4, kv.data(), work.data(), 3, text.data(), 24, lengths.data(),
                           confidences.data()) == 3);
    CHECK(std::string(text.data(), static_cast<std::size_t>(lengths[0])) == complete("hist"));
    // The Q8_0 completer on the held-out lines: what M5.46c3 needs before serving it.
    const nn::EvalScore score = nn::evaluate_completer(complete);
    MESSAGE("Q8_0 completer held-out score: " << score.correct << "/" << score.total);
    CHECK(score.total == 21);
    CHECK(score.correct >= score.floor);  // holds the F32 completer's floor
    CHECK(score.correct == 20);           // pinned: a change shows up here
}

TEST_CASE("fs::complete refuses a Q8_0 model with a mismatched matrix before any step (M5.46c2)") {
    constexpr fs::Q8TransformerRef q8 = fs::completer_q8_model();
    std::vector<fs::Q8LayerRef> layers(q8.layers, q8.layers + q8.n_layers);  // NOLINT
    layers[0].w2.cols = 64;
    fs::Q8TransformerRef bad = q8;
    bad.layers = layers.data();
    std::vector<float> kv(fs::kv_floats(q8), -3.0F);
    std::vector<float> work(fs::complete_floats(q8));
    std::array<char, 32> out{};
    float confidence = 0.0F;
    std::size_t steps = 99;
    CHECK(fs::complete(bad, static_cast<const char*>(fs::kCompleterAlphabet), sizeof fs::kCompleterAlphabet - 1, "hi",
                       2, kv.data(), work.data(), out.data(), out.size(), &confidence, &steps) == -1);
    CHECK(steps == 0);
    CHECK(kv == std::vector<float>(kv.size(), -3.0F));
}

TEST_CASE("the completer service answers with the Q8_0 completer and names its file (M5.46c3)") {
    namespace svc = fs::completion;
    constexpr fs::Q8TransformerRef q8 = fs::completer_q8_model();
    const svc::Info info = svc::info(q8);
    CHECK(info.model_hash == fs::kCompleterQ8FileHash);
    CHECK(info.eval_set_hash == svc::kCompleterEvalSetHash);
    CHECK(info.eval_floor == svc::kCompleterEvalFloor);
    CHECK(info.max_prefix == 22);
    std::vector<float> kv(fs::kv_floats(q8));
    std::vector<float> work(fs::complete_floats(q8));
    const char* alphabet = static_cast<const char*>(fs::kCompleterAlphabet);
    const std::size_t alen = sizeof fs::kCompleterAlphabet - 1;
    for (const std::string_view prefix : {"hist", "say cancel g", "DO"}) {
        CAPTURE(prefix);
        svc::Request req;
        for (std::size_t i = 0; i < prefix.size(); ++i) {
            req.prefix[i] = prefix[i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
        }
        req.length = static_cast<std::uint32_t>(prefix.size());
        std::array<char, svc::kMaxText> out{};
        float confidence = 0.0F;
        std::size_t steps = 0;
        const long n = fs::complete(q8, alphabet, alen, prefix.data(), prefix.size(), kv.data(), work.data(),
                                    out.data(), out.size(), &confidence, &steps);
        const svc::Reply r = svc::answer(q8, alphabet, alen, req, kv.data(), work.data());
        CHECK(r.steps == steps);
        if (n < 0) {
            CHECK(r.status == svc::kRefused);
            continue;
        }
        REQUIRE(r.status == svc::kOk);
        CHECK(std::string_view(static_cast<const char*>(r.rest), r.length) ==
              std::string_view(out.data(), static_cast<std::size_t>(n)));
        CHECK(r.confidence_bits == std::bit_cast<std::uint32_t>(confidence));
        const svc::TopReply top = svc::answer_top(q8, alphabet, alen, svc::TopRequest{.k = svc::kTop, .request = req},
                                                  kv.data(), work.data());
        REQUIRE(top.status == svc::kOk);
        CHECK(top.count == svc::kTop);
        CHECK(top.alternatives[0].length == r.length);
        // Every alternative, its confidence and the step count are fs::complete_k's over the Q8 model.
        std::array<char, std::size_t{svc::kTop} * svc::kTopText> alts{};
        std::array<long, svc::kTop> lengths{};
        std::array<float, svc::kTop> confidences{};
        std::size_t top_steps = 0;
        REQUIRE(fs::complete_k(q8, alphabet, alen, prefix.data(), prefix.size(), kv.data(), work.data(), svc::kTop,
                               alts.data(), svc::kTopText, lengths.data(), confidences.data(),
                               &top_steps) == static_cast<long>(svc::kTop));
        CHECK(top.steps == top_steps);
        for (std::size_t i = 0; i < svc::kTop; ++i) {
            CAPTURE(i);
            const svc::Alternative& alt =
                top.alternatives[i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
            REQUIRE(alt.length == static_cast<std::uint32_t>(lengths.at(i)));
            CHECK(std::string_view(static_cast<const char*>(alt.rest), alt.length) ==
                  std::string_view(alts.data() + (i * svc::kTopText), alt.length));
            CHECK(alt.confidence_bits == std::bit_cast<std::uint32_t>(confidences.at(i)));
        }
    }
}

TEST_CASE("the Q8_0 completer's baked weights hash to what the exporter computed (M5.46c3)") {
    constexpr fs::Q8TransformerRef q8 = fs::completer_q8_model();
    CHECK(fs::q8_param_hash(q8) == fs::kCompleterQ8ParamHash);
    CHECK(fs::q8_param_hash(Q8Completer(fs::completer_model()).ref) == fs::kCompleterQ8ParamHash);
    // Any altered weight changes it.
    std::vector<std::int8_t> values(q8.w_out.values, q8.w_out.values + (q8.w_out.rows * q8.w_out.cols));  // NOLINT
    values[5] = static_cast<std::int8_t>(values[5] ^ 1);
    fs::Q8TransformerRef altered = q8;
    altered.w_out.values = values.data();
    CHECK(fs::q8_param_hash(altered) != fs::kCompleterQ8ParamHash);
    altered = q8;
    altered.max_seq = 23;
    CHECK(fs::q8_param_hash(altered) != fs::kCompleterQ8ParamHash);
    altered.d_ff = 31;  // shapes no longer fit
    CHECK(fs::q8_param_hash(altered) == 0);
}

TEST_CASE("fs::gguf_q8_file_hash recomputes the GGUF Q8_0 file's hash from the baked arrays (M5.46d)") {
    constexpr fs::Q8TransformerRef q8 = fs::completer_q8_model();
    CHECK(fs::gguf_q8_file_hash(q8) == fs::kCompleterQ8FileHash);
    CHECK(fs::gguf_q8_file_hash(q8) ==
          nn::fnv1a64(nn::save_gguf(nn::CommandCompleter::train_default().model(), nn::GgufWeights::Q8_0)));
    // Other shapes too, including more than one layer (names "blk.0." and "blk.1."), and more than
    // ten layers (two-digit names).
    for (const std::size_t layers : {std::size_t{2}, std::size_t{11}}) {
        CAPTURE(layers);
        const nn::TinyTransformer t(
            nn::TransformerConfig{
                .vocab = 40, .d_model = 32, .n_heads = 2, .d_ff = 64, .n_layers = layers, .max_seq = 9},
            layers);
        const auto params = t.parameters();
        std::vector<nn::Q8Matrix> kept;
        kept.reserve((6 * layers) + 1);
        const auto quantize = [&kept](const nn::Tensor& w) {
            kept.push_back(nn::quantize_q8_0(nn::ref::transpose(w).value()));
            const nn::Q8Matrix& q = kept.back();
            return fs::Q8Ref{.scales = q.scales.data(), .values = q.values.data(), .rows = q.rows, .cols = q.cols};
        };
        std::vector<fs::Q8LayerRef> refs;
        for (std::size_t l = 0; l < layers; ++l) {
            const std::size_t b = 2 + (8 * l);
            refs.push_back({.attn_gain = params[b]->data().data(),
                            .wq = quantize(*params[b + 1]),
                            .wk = quantize(*params[b + 2]),
                            .wv = quantize(*params[b + 3]),
                            .wo = quantize(*params[b + 4]),
                            .mlp_gain = params[b + 5]->data().data(),
                            .w1 = quantize(*params[b + 6]),
                            .w2 = quantize(*params[b + 7])});
        }
        const std::size_t tail = 2 + (8 * layers);
        const fs::Q8TransformerRef m{.vocab = 40,
                                     .d_model = 32,
                                     .n_heads = 2,
                                     .d_ff = 64,
                                     .n_layers = layers,
                                     .max_seq = 9,
                                     .tok_emb = params[0]->data().data(),
                                     .pos_emb = params[1]->data().data(),
                                     .layers = refs.data(),
                                     .final_gain = params[tail]->data().data(),
                                     .w_out = quantize(*params[tail + 1])};
        CHECK(fs::gguf_q8_file_hash(m) == nn::fnv1a64(nn::save_gguf(t, nn::GgufWeights::Q8_0)));
    }
    fs::Q8TransformerRef bad = q8;
    bad.d_ff = 31;
    CHECK(fs::gguf_q8_file_hash(bad) == 0);
}

TEST_CASE("a Q8_0 completer's Info names the file its weights hash to, so altered weights name another (M5.46d)") {
    namespace svc = fs::completion;
    constexpr fs::Q8TransformerRef q8 = fs::completer_q8_model();
    std::vector<std::uint16_t> scales(q8.w_out.scales,
                                      q8.w_out.scales + (q8.w_out.rows * q8.w_out.cols / fs::kQ8Block));  // NOLINT
    scales[0] = static_cast<std::uint16_t>(scales[0] ^ 1U);
    fs::Q8TransformerRef altered = q8;
    altered.w_out.scales = scales.data();
    CHECK(svc::info(q8).model_hash == fs::kCompleterQ8FileHash);
    CHECK(svc::info(altered).model_hash != fs::kCompleterQ8FileHash);
    CHECK(svc::info(altered).model_hash != 0);
}

TEST_CASE("completer Info names the weight format by its GGUF type id (M5.76)") {
    namespace svc = fs::completion;
    static_assert(sizeof(svc::Info) <= 112, "fits one IPC message");
    static_assert(svc::kWeightsF32 == 0 && svc::kWeightsQ8_0 == 8, "GGUF tensor type ids");
    const svc::Info f32 = svc::info(fs::completer_model());
    CHECK(f32.weights == svc::kWeightsF32);
    CHECK(f32.reserved == 0);
    const svc::Info q8 = svc::info(fs::completer_q8_model());
    CHECK(q8.weights == svc::kWeightsQ8_0);
    CHECK(q8.reserved == 0);
    // Two servers with the same file hash but a different format would be a lie; the format is part
    // of what a client checks, so a zeroed Info (format F32) is not the Q8_0 server.
    CHECK(svc::Info{}.weights != svc::kWeightsQ8_0);
}

TEST_CASE("fits_service_stack is the kernel completer's stack budget, shared with the exporter (M5.78 review)") {
    namespace fs = aios::nn::fs;
    const fs::Q8TransformerRef baked = fs::completer_q8_model();
    CHECK(fs::completion::fits_service_stack(baked));
    // The same model with a 1024-wide MLP passes the hosted bounds but not the service's 12 KiB.
    fs::Q8TransformerRef wide = baked;
    wide.d_ff = 1024;
    CHECK((fs::kv_floats(wide) + fs::complete_floats(wide)) * sizeof(float) > fs::completion::kServiceBufferBytes);
    CHECK_FALSE(fs::completion::fits_service_stack(wide));
    // Exactly at the budget still fits.
    CHECK(
        fs::completion::fits_service_stack(baked, (fs::kv_floats(baked) + fs::complete_floats(baked)) * sizeof(float)));
    CHECK_FALSE(fs::completion::fits_service_stack(
        baked, ((fs::kv_floats(baked) + fs::complete_floats(baked)) * sizeof(float)) - 1));
}

namespace {

/// Hosted complete_k against fs::complete_k on one model, text, confidence bits and refusals alike.
/// Returns whether the hosted side answered.
template <typename Hosted, typename Baked>
bool check_complete_k_parity(const Hosted& hosted, const Baked& baked, std::string_view prefix) {
    constexpr std::size_t kStride = 32;
    constexpr std::size_t kK = 3;
    std::vector<float> kv(fs::kv_floats(baked));
    std::vector<float> work(fs::complete_floats(baked));
    std::string out(kK * kStride, '?');
    std::array<long, kK> lengths{};
    std::array<float, kK> confidences{};
    const auto want = hosted.complete_k(prefix, kK);
    const long n = fs::complete_k(baked, static_cast<const char*>(fs::kCompleterAlphabet),
                                  sizeof fs::kCompleterAlphabet - 1, prefix.data(), prefix.size(), kv.data(),
                                  work.data(), kK, out.data(), kStride, lengths.data(), confidences.data());
    CAPTURE(prefix);
    REQUIRE(want.has_value() == (n >= 0));
    if (!want) {
        return false;
    }
    REQUIRE(static_cast<std::size_t>(n) == want->size());
    for (std::size_t i = 0; i < want->size(); ++i) {
        CAPTURE(i);
        CHECK(out.substr(i * kStride, static_cast<std::size_t>(lengths.at(i))) == (*want)[i].text);
        CHECK(std::bit_cast<std::uint32_t>(confidences.at(i)) == std::bit_cast<std::uint32_t>((*want)[i].confidence));
    }
    return true;
}

}  // namespace

TEST_CASE("hosted and freestanding complete_k agree at the window's edge, F32 and Q8_0 (M5.83)") {
    const nn::CommandCompleter& f32 = nn::CommandCompleter::train_default();
    const auto q8_model = nn::load_gguf_q8_transformer(nn::save_gguf(f32.model(), nn::GgufWeights::Q8_0));
    REQUIRE(q8_model.has_value());
    const nn::Q8CommandCompleter q8(*q8_model, fs::kCompleterQ8FileHash);  // NOLINT(bugprone-unchecked-optional-access)
    const std::size_t max_prefix = f32.max_prefix();
    REQUIRE(max_prefix == q8.max_prefix());
    REQUIRE(max_prefix + 2 == fs::completer_model().max_seq);
    // Prefixes whose completions run into the last positions of the window, and prefixes that fill it:
    // the hosted and freestanding decoders must stop (or refuse) at the same step.
    const std::string_view seeds[] = {"history history history history", "say cancel goal say cancel goal",
                                      "approve approve approve approve", "do remember do remember do rem",
                                      "explain explain explain explain"};
    std::size_t checked = 0;
    std::size_t answered = 0;
    for (const std::string_view seed : seeds) {
        for (std::size_t len = max_prefix - 6; len <= max_prefix + 1 && len <= seed.size(); ++len) {
            answered += check_complete_k_parity(f32, fs::completer_model(), seed.substr(0, len)) ? 1U : 0U;
            answered += check_complete_k_parity(q8, fs::completer_q8_model(), seed.substr(0, len)) ? 1U : 0U;
            ++checked;
        }
    }
    CHECK(checked == 5 * 8);
    MESSAGE("window-edge prefixes answered: " << answered << " of " << 2 * checked);
    CHECK(answered > 0);            // both outcomes are covered: answers at the edge,
    CHECK(answered < 2 * checked);  // and refusals past it
}

TEST_CASE("the default Q8_0 blob's source file is the canonical file the kernel verifies (M5.92)") {
    // kCompleterQ8SourceHash names the bytes the header was baked from (provenance); for the default
    // blob that is save_gguf's own canonical file, so it equals kCompleterQ8FileHash.
    const auto bytes = nn::save_gguf(nn::CommandCompleter::train_default().model(), nn::GgufWeights::Q8_0);
    CHECK(fs::kCompleterQ8SourceHash == nn::fnv1a64(bytes));
    CHECK(fs::kCompleterQ8SourceHash == fs::kCompleterQ8FileHash);
}

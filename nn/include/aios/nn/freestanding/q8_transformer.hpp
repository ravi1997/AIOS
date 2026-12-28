#pragma once

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/q8.hpp"
#include "aios/nn/freestanding/transformer.hpp"

/// Freestanding TinyTransformer step over Q8_0 weights (roadmap M5.46b): the same operations in the
/// same order as fs::step, with each matrix product a q8_matvec, so the logits are the hosted
/// Q8Transformer::step's bit for bit. Embeddings and gains stay F32, as in the hosted model.
namespace aios::nn::fs {

/// One decoder layer; every matrix one output per row ([out, in]), as save_gguf(..., Q8_0) stores it.
struct Q8LayerRef {
    const float* attn_gain;  ///< [d_model]
    Q8Ref wq;                ///< [d_model, d_model]
    Q8Ref wk;
    Q8Ref wv;
    Q8Ref wo;
    const float* mlp_gain;  ///< [d_model]
    Q8Ref w1;               ///< [d_ff, d_model]
    Q8Ref w2;               ///< [d_model, d_ff]
};

/// TransformerRef with Q8_0 matrices.
struct Q8TransformerRef {
    std::size_t vocab;
    std::size_t d_model;
    std::size_t n_heads;
    std::size_t d_ff;
    std::size_t n_layers;
    std::size_t max_seq;
    const float* tok_emb;  ///< [vocab, d_model]
    const float* pos_emb;  ///< [max_seq, d_model]
    const Q8LayerRef* layers;
    const float* final_gain;  ///< [d_model]
    Q8Ref w_out;              ///< [vocab, d_model]
};

/// Floats of key/value cache: as kv_floats.
[[nodiscard]] constexpr std::size_t kv_floats_q8(const Q8TransformerRef& m) noexcept {
    return 2 * m.n_layers * m.max_seq * m.d_model;
}

/// Floats of working memory one step needs: step_floats plus one dequantised row of the widest input.
[[nodiscard]] constexpr std::size_t step_q8_floats(const Q8TransformerRef& m) noexcept {
    return (6 * m.d_model) + m.d_ff + (2 * m.max_seq) + (2 * m.vocab) + (m.d_ff > m.d_model ? m.d_ff : m.d_model);
}

/// Whether every matrix has the shape the configuration implies, in whole Q8_0 blocks, and d_model
/// splits into n_heads heads.
[[nodiscard]] constexpr bool q8_shapes_ok(const Q8TransformerRef& m) noexcept {
    const auto is = [](const Q8Ref& w, std::size_t rows, std::size_t cols) {
        return w.rows == rows && w.cols == cols && cols % kQ8Block == 0;
    };
    if (m.n_heads == 0 || m.d_model % m.n_heads != 0 || !is(m.w_out, m.vocab, m.d_model)) {
        return false;
    }
    for (std::size_t l = 0; l < m.n_layers; ++l) {
        const Q8LayerRef& layer = m.layers[l];  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        const std::size_t d = m.d_model;
        if (!is(layer.wq, d, d) || !is(layer.wk, d, d) || !is(layer.wv, d, d) || !is(layer.wo, d, d) ||
            !is(layer.w1, m.d_ff, d) || !is(layer.w2, d, m.d_ff)) {
            return false;
        }
    }
    return true;
}

/// Overloads that let fs::complete and fs::complete_k run a Q8_0 model (M5.46c2): they check
/// weights_ok() before any step, so step() itself does not repeat the shape checks.
[[nodiscard]] constexpr bool weights_ok(const Q8TransformerRef& m) noexcept {
    return q8_shapes_ok(m);
}
[[nodiscard]] constexpr std::size_t kv_floats(const Q8TransformerRef& m) noexcept {
    return kv_floats_q8(m);
}
[[nodiscard]] constexpr std::size_t step_floats(const Q8TransformerRef& m) noexcept {
    return step_q8_floats(m);
}
[[nodiscard]] constexpr std::size_t complete_floats(const Q8TransformerRef& m) noexcept {
    return step_q8_floats(m) + (3 * m.vocab);
}

/// fs::step over Q8_0 weights, for a model that passed q8_shapes_ok (pos < max_seq, token < vocab).
inline void step(const Q8TransformerRef& m, float* kv, std::size_t pos, std::uint32_t token, float* work,
                 float* logits) noexcept {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    float* row = work + (6 * m.d_model) + m.d_ff + (2 * m.max_seq) + (2 * m.vocab);
    detail::step_with(m, kv, pos, token, work, logits,
                      [row](const float* x, std::size_t, const Q8Ref& w, std::size_t, float* out) {
                          (void)q8_matvec(x, w, row, out);  // shapes checked by the caller
                      });
}

/// fs::step over Q8_0 weights: decodes `token` at `pos`, writes this position's keys and values and
/// the logits [vocab]. `work` holds step_q8_floats(m) floats; `kv` holds kv_floats_q8(m). Returns
/// false, writing nothing, when the shapes are wrong (q8_shapes_ok), pos >= max_seq or token >= vocab.
[[nodiscard]] inline bool step_q8(const Q8TransformerRef& m, float* kv, std::size_t pos, std::uint32_t token,
                                  float* work, float* logits) noexcept {
    if (!q8_shapes_ok(m) || pos >= m.max_seq || token >= m.vocab) {
        return false;
    }
    step(m, kv, pos, token, work, logits);
    return true;
}

}  // namespace aios::nn::fs

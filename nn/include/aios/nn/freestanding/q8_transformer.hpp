#pragma once

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/q4.hpp"
#include "aios/nn/freestanding/q8.hpp"
#include "aios/nn/freestanding/transformer.hpp"

/// Freestanding TinyTransformer step over Q8_0 weights (roadmap M5.46b), and Q4_0 since M5.72: the same
/// operations in the same order as fs::step, with each matrix product a q8_matvec or q4_matvec, so the
/// logits are the hosted Q8Transformer's or Q4Transformer's step bit for bit. Embeddings and gains
/// stay F32, as in the hosted models. The "q8" names (step_q8, q8_shapes_ok, ...) take either format.
namespace aios::nn::fs {

/// One decoder layer with quantised matrices M (Q8Ref, or Q4Ref from q4.hpp, M5.72); every matrix
/// one output per row ([out, in]), as save_gguf(..., Q8_0 or Q4_0) stores it.
template <typename M>
struct QuantLayerRef {
    const float* attn_gain;  ///< [d_model]
    M wq;                    ///< [d_model, d_model]
    M wk;
    M wv;
    M wo;
    const float* mlp_gain;  ///< [d_model]
    M w1;                   ///< [d_ff, d_model]
    M w2;                   ///< [d_model, d_ff]
};

/// TransformerRef with quantised matrices M.
template <typename M>
struct QuantTransformerRef {
    std::size_t vocab;
    std::size_t d_model;
    std::size_t n_heads;
    std::size_t d_ff;
    std::size_t n_layers;
    std::size_t max_seq;
    const float* tok_emb;  ///< [vocab, d_model]
    const float* pos_emb;  ///< [max_seq, d_model]
    const QuantLayerRef<M>* layers;
    const float* final_gain;  ///< [d_model]
    M w_out;                  ///< [vocab, d_model]
};

using Q8LayerRef = QuantLayerRef<Q8Ref>;
using Q8TransformerRef = QuantTransformerRef<Q8Ref>;
using Q4LayerRef = QuantLayerRef<Q4Ref>;
using Q4TransformerRef = QuantTransformerRef<Q4Ref>;

/// Each quantised format's block width and matrix-vector product (dequantise a row into `row`,
/// then the canonical dot).
[[nodiscard]] constexpr std::size_t block_of(const Q8Ref& /*w*/) noexcept {
    return kQ8Block;
}
[[nodiscard]] constexpr std::size_t block_of(const Q4Ref& /*w*/) noexcept {
    return kQ4Block;
}
inline bool quant_matvec(const float* x, const Q8Ref& w, float* row, float* out) noexcept {
    return q8_matvec(x, w, row, out);
}
inline bool quant_matvec(const float* x, const Q4Ref& w, float* row, float* out) noexcept {
    return q4_matvec(x, w, row, out);
}

/// Floats of key/value cache: as kv_floats.
template <typename M>
[[nodiscard]] constexpr std::size_t kv_floats_q8(const QuantTransformerRef<M>& m) noexcept {
    return 2 * m.n_layers * m.max_seq * m.d_model;
}

/// Floats of working memory one step needs: step_floats plus one dequantised row of the widest input.
template <typename M>
[[nodiscard]] constexpr std::size_t step_q8_floats(const QuantTransformerRef<M>& m) noexcept {
    return (6 * m.d_model) + m.d_ff + (2 * m.max_seq) + (2 * m.vocab) + (m.d_ff > m.d_model ? m.d_ff : m.d_model);
}

/// Whether every matrix has the shape the configuration implies, in whole blocks, and d_model
/// splits into n_heads heads.
template <typename M>
[[nodiscard]] constexpr bool q8_shapes_ok(const QuantTransformerRef<M>& m) noexcept {
    const auto is = [](const M& w, std::size_t rows, std::size_t cols) {
        return w.rows == rows && w.cols == cols && cols % block_of(w) == 0;
    };
    if (m.n_heads == 0 || m.d_model % m.n_heads != 0 || !is(m.w_out, m.vocab, m.d_model)) {
        return false;
    }
    for (std::size_t l = 0; l < m.n_layers; ++l) {
        const QuantLayerRef<M>& layer = m.layers[l];  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        const std::size_t d = m.d_model;
        if (!is(layer.wq, d, d) || !is(layer.wk, d, d) || !is(layer.wv, d, d) || !is(layer.wo, d, d) ||
            !is(layer.w1, m.d_ff, d) || !is(layer.w2, d, m.d_ff)) {
            return false;
        }
    }
    return true;
}

/// FNV-1a 64 over a Q8_0 model's configuration (six u64, little-endian), its F32 embeddings and gains
/// (bit patterns) and each matrix's F16 scales then int8 values, in TinyTransformer::parameters()
/// order. The exporter bakes it as kCompleterQ8ParamHash, so a server can check its weights were not
/// altered before it answers (M5.46c3, as model_file_hash does for F32). 0 when q8_shapes_ok fails.
[[nodiscard]] inline std::uint64_t q8_param_hash(const Q8TransformerRef& m) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    if (!q8_shapes_ok(m)) {
        return 0;
    }
    std::uint64_t h = 0xcbf29ce484222325ULL;
    const auto byte = [&h](std::uint64_t b) {
        h ^= b & 0xFFU;
        h *= 0x100000001b3ULL;
    };
    const auto put = [&byte](std::uint64_t v, int bytes) {
        for (int i = 0; i < bytes; ++i) {
            byte(v >> (8 * i));
        }
    };
    const auto floats = [&put](const float* x, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            put(__builtin_bit_cast(std::uint32_t, x[i]), 4);
        }
    };
    const auto matrix = [&put](const Q8Ref& w) {
        for (std::size_t i = 0; i < w.rows * (w.cols / kQ8Block); ++i) {
            put(w.scales[i], 2);
        }
        for (std::size_t i = 0; i < w.rows * w.cols; ++i) {
            put(static_cast<std::uint8_t>(w.values[i]), 1);
        }
    };
    put(m.vocab, 8);  // one by one: a braced list would need std::initializer_list
    put(m.d_model, 8);
    put(m.n_heads, 8);
    put(m.d_ff, 8);
    put(m.n_layers, 8);
    put(m.max_seq, 8);
    floats(m.tok_emb, m.vocab * m.d_model);
    floats(m.pos_emb, m.max_seq * m.d_model);
    for (std::size_t l = 0; l < m.n_layers; ++l) {
        const Q8LayerRef& layer = m.layers[l];
        floats(layer.attn_gain, m.d_model);
        matrix(layer.wq);
        matrix(layer.wk);
        matrix(layer.wv);
        matrix(layer.wo);
        floats(layer.mlp_gain, m.d_model);
        matrix(layer.w1);
        matrix(layer.w2);
    }
    floats(m.final_gain, m.d_model);
    matrix(m.w_out);
    return h;
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

/// Overloads that let fs::complete and fs::complete_k run a Q8_0 model (M5.46c2): they check
/// weights_ok() before any step, so step() itself does not repeat the shape checks.
template <typename M>
[[nodiscard]] constexpr bool weights_ok(const QuantTransformerRef<M>& m) noexcept {
    return q8_shapes_ok(m);
}
template <typename M>
[[nodiscard]] constexpr std::size_t kv_floats(const QuantTransformerRef<M>& m) noexcept {
    return kv_floats_q8(m);
}
template <typename M>
[[nodiscard]] constexpr std::size_t step_floats(const QuantTransformerRef<M>& m) noexcept {
    return step_q8_floats(m);
}
template <typename M>
[[nodiscard]] constexpr std::size_t complete_floats(const QuantTransformerRef<M>& m) noexcept {
    return step_q8_floats(m) + (3 * m.vocab);
}

/// fs::step over Q8_0 weights, for a model that passed q8_shapes_ok (pos < max_seq, token < vocab).
template <typename M>
inline void step(const QuantTransformerRef<M>& m, float* kv, std::size_t pos, std::uint32_t token, float* work,
                 float* logits) noexcept {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    float* row = work + (6 * m.d_model) + m.d_ff + (2 * m.max_seq) + (2 * m.vocab);
    detail::step_with(m, kv, pos, token, work, logits,
                      [row](const float* x, std::size_t, const M& w, std::size_t, float* out) {
                          (void)quant_matvec(x, w, row, out);  // shapes checked by the caller
                      });
}

/// fs::step over Q8_0 weights: decodes `token` at `pos`, writes this position's keys and values and
/// the logits [vocab]. `work` holds step_q8_floats(m) floats; `kv` holds kv_floats_q8(m). Returns
/// false, writing nothing, when the shapes are wrong (q8_shapes_ok), pos >= max_seq or token >= vocab.
template <typename M>
[[nodiscard]] inline bool step_q8(const QuantTransformerRef<M>& m, float* kv, std::size_t pos, std::uint32_t token,
                                  float* work, float* logits) noexcept {
    if (!q8_shapes_ok(m) || pos >= m.max_seq || token >= m.vocab) {
        return false;
    }
    step(m, kv, pos, token, work, logits);
    return true;
}

}  // namespace aios::nn::fs

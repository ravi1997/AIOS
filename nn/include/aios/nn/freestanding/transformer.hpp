#pragma once

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/mlp.hpp"
#include "aios/nn/math.hpp"

/// Freestanding TinyTransformer decoding and greedy command completion (roadmap M5.42a): no std
/// library, no heap, no exceptions. The caller owns every buffer. Each step is bit-identical to
/// TinyTransformer::step (nn/src/transformer_blocks.hpp step_pass): the same canonical dot and sum
/// (fixed 16-lane order), correctly rounded sqrt, in-house exp and sigmoid, and the same operation
/// order, so a kernel user program completes a command exactly like the hosted CommandCompleter.
namespace aios::nn::fs {

/// One decoder layer; every matrix is row-major [in, out] like the hosted Tensor parameters.
struct LayerRef {
    const float* attn_gain;  ///< [d_model]
    const float* wq;         ///< [d_model, d_model]
    const float* wk;
    const float* wv;
    const float* wo;
    const float* mlp_gain;  ///< [d_model]
    const float* w1;        ///< [d_model, d_ff]
    const float* w2;        ///< [d_ff, d_model]
};

/// A TinyTransformer's configuration and weights, in TinyTransformer::parameters() order.
struct TransformerRef {
    std::size_t vocab;
    std::size_t d_model;
    std::size_t n_heads;
    std::size_t d_ff;
    std::size_t n_layers;
    std::size_t max_seq;
    const float* tok_emb;  ///< [vocab, d_model]
    const float* pos_emb;  ///< [max_seq, d_model]
    const LayerRef* layers;
    const float* final_gain;  ///< [d_model]
    const float* w_out;       ///< [d_model, vocab]
};

inline constexpr float kNormEps = 1e-5F;  // must equal detail::kNormEps in transformer_blocks.hpp

/// Floats of key/value cache a model needs: keys and values for every layer and position.
[[nodiscard]] constexpr std::size_t kv_floats(const TransformerRef& m) noexcept {
    return 2 * m.n_layers * m.max_seq * m.d_model;
}

/// Floats of working memory one step needs.
[[nodiscard]] constexpr std::size_t step_floats(const TransformerRef& m) noexcept {
    return (6 * m.d_model) + m.d_ff + (2 * m.max_seq) + (2 * m.vocab);
}

/// IEEE 754 square root, correctly rounded (so equal to std::sqrt), without libm.
[[nodiscard]] inline float sqrt_f(float x) noexcept {
#if defined(__x86_64__)
    float r;
    asm("sqrtss %1, %0" : "=x"(r) : "x"(x));  // NOLINT(hicpp-no-assembler)
    return r;
#else
    return __builtin_sqrtf(x);
#endif
}

/// Canonical sum of n values (ref::sum): the same 16-lane order as dot_strided.
[[nodiscard]] inline float sum(const float* x, std::size_t n) noexcept {
    float total = 0.0F;
    for (std::size_t begin = 0; begin < n; begin += kBlock) {
        const std::size_t end = n - begin < kBlock ? n : begin + kBlock;
        float lane[kLanes] = {};  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        for (std::size_t i = begin; i < end; ++i) {
            lane[(i - begin) % kLanes] = lane[(i - begin) % kLanes] + x[i];
        }
        for (std::size_t h = kLanes / 2; h >= 1; h /= 2) {
            for (std::size_t l = 0; l < h; ++l) {
                lane[l] = lane[l] + lane[l + h];
            }
        }
        total = total + lane[0];
    }
    return canonical_nan(total);
}

/// out[j] = x . w[:, j] for w row-major [k, n] (ref::matmul of a [1, k] row).
inline void matvec(const float* x, std::size_t k, const float* w, std::size_t n, float* out) noexcept {
    for (std::size_t j = 0; j < n; ++j) {
        out[j] = dot_strided(x, 1, w + j, n, k);
    }
}

/// ref::rms_norm_rows for one row.
inline void rms_norm(const float* x, const float* gain, std::size_t n, float* out) noexcept {
    const float mean_sq = dot_strided(x, 1, x, 1, n) / static_cast<float>(n);
    const float inv = 1.0F / sqrt_f(mean_sq + kNormEps);
    for (std::size_t c = 0; c < n; ++c) {
        const float scaled = x[c] * inv;
        out[c] = scaled * gain[c];
    }
}

/// ref::softmax_rows for one row.
inline void softmax(const float* in, std::size_t n, float* out) noexcept {
    float m = -math::detail::kInf;
    for (std::size_t c = 0; c < n; ++c) {
        m = in[c] > m ? in[c] : m;
    }
    if (m == -math::detail::kInf) {
        for (std::size_t c = 0; c < n; ++c) {
            out[c] = 0.0F;
        }
        return;
    }
    for (std::size_t c = 0; c < n; ++c) {
        out[c] = math::exp(in[c] - m);
    }
    const float s = sum(out, n);
    for (std::size_t c = 0; c < n; ++c) {
        out[c] = out[c] / s;
    }
}

/// Decodes `token` at position `pos` (0 <= pos < max_seq, token < vocab, positions 0..pos-1 already
/// decoded into kv), writes this position's keys and values and the logits [vocab]. `work` holds
/// step_floats(m) floats; `kv` holds kv_floats(m). Bit-identical to TinyTransformer::step.
inline void step(const TransformerRef& m, float* kv, std::size_t pos, std::uint32_t token, float* work,
                 float* logits) noexcept {
    const std::size_t d = m.d_model;
    const std::size_t dh = d / m.n_heads;
    float* x = work;
    float* h = x + d;
    float* q = h + d;
    float* heads = q + d;
    float* t = heads + d;
    float* a = t + d;               // d_ff
    float* scores = a + m.d_ff;     // max_seq
    float* p = scores + m.max_seq;  // max_seq
    for (std::size_t c = 0; c < d; ++c) {
        x[c] = m.tok_emb[(token * d) + c] + m.pos_emb[(pos * d) + c];
    }
    const float scale = 1.0F / sqrt_f(static_cast<float>(dh));
    for (std::size_t l = 0; l < m.n_layers; ++l) {
        const LayerRef& layer = m.layers[l];
        float* keys = kv + (2 * l * m.max_seq * d);
        float* values = keys + (m.max_seq * d);
        rms_norm(x, layer.attn_gain, d, h);
        matvec(h, d, layer.wq, d, q);
        matvec(h, d, layer.wk, d, keys + (pos * d));
        matvec(h, d, layer.wv, d, values + (pos * d));
        for (std::size_t head = 0; head < m.n_heads; ++head) {
            const std::size_t first = head * dh;
            for (std::size_t j = 0; j <= pos; ++j) {
                scores[j] = dot_strided(q + first, 1, keys + (j * d) + first, 1, dh) * scale;
            }
            softmax(scores, pos + 1, p);
            for (std::size_t c = 0; c < dh; ++c) {
                heads[first + c] = dot_strided(p, 1, values + first + c, d, pos + 1);
            }
        }
        matvec(heads, d, layer.wo, d, t);
        for (std::size_t c = 0; c < d; ++c) {
            x[c] = x[c] + t[c];
        }
        rms_norm(x, layer.mlp_gain, d, h);
        matvec(h, d, layer.w1, m.d_ff, a);
        for (std::size_t i = 0; i < m.d_ff; ++i) {
            a[i] = a[i] * math::sigmoid(a[i]);  // SiLU
        }
        matvec(a, m.d_ff, layer.w2, d, t);
        for (std::size_t c = 0; c < d; ++c) {
            x[c] = x[c] + t[c];
        }
    }
    rms_norm(x, m.final_gain, d, h);
    matvec(h, d, m.w_out, m.vocab, logits);
}

/// Floats of working memory complete() needs, besides kv: one step plus the logits and their softmax.
[[nodiscard]] constexpr std::size_t complete_floats(const TransformerRef& m) noexcept {
    return step_floats(m) + (2 * m.vocab);
}

/// The same model with a shorter context window (at most `max_seq` positions), for callers with
/// little memory: kv_floats and complete_floats shrink with it, and complete() matches the full
/// model on every line that ends within the window (positions are absolute, so nothing shifts).
[[nodiscard]] constexpr TransformerRef with_context(TransformerRef m, std::size_t max_seq) noexcept {
    if (max_seq < m.max_seq) {
        m.max_seq = max_seq;
    }
    return m;
}

/// Greedy completion of `prefix` (CommandCompleter::complete): token i is alphabet[i], token 0 ('\n')
/// ends a line. Writes the rest of the line to out (at most out_cap chars, no terminator) and the
/// product of the chosen tokens' probabilities to *confidence. Returns the length written, or -1 when
/// the prefix has a '\n' or a character outside the alphabet, is longer than max_seq - 2, or out is
/// too small. kv holds kv_floats(m) floats and work complete_floats(m).
[[nodiscard]] inline long complete(const TransformerRef& m, const char* alphabet, std::size_t alphabet_len,
                                   const char* prefix, std::size_t prefix_len, float* kv, float* work, char* out,
                                   std::size_t out_cap, float* confidence) noexcept {
    if (m.max_seq < 3 || prefix_len > m.max_seq - 2 || alphabet_len != m.vocab) {
        return -1;
    }
    float* logits = work + step_floats(m);
    float* probs = logits + m.vocab;
    std::size_t pos = 0;
    step(m, kv, pos++, 0, work, logits);  // '\n': a command starts a line
    for (std::size_t i = 0; i < prefix_len; ++i) {
        std::size_t token = 0;
        for (std::size_t c = 1; c < alphabet_len; ++c) {
            if (alphabet[c] == prefix[i]) {
                token = c;
            }
        }
        if (token == 0) {
            return -1;
        }
        step(m, kv, pos++, static_cast<std::uint32_t>(token), work, logits);
    }
    float conf = 1.0F;
    std::size_t len = 0;
    while (true) {
        const std::size_t next = argmax(logits, m.vocab);
        softmax(logits, m.vocab, probs);
        conf *= probs[next];
        if (next == 0) {
            break;
        }
        if (len == out_cap) {
            return -1;
        }
        out[len++] = alphabet[next];
        if (pos == m.max_seq) {
            break;
        }
        step(m, kv, pos++, static_cast<std::uint32_t>(next), work, logits);
    }
    *confidence = conf;
    return static_cast<long>(len);
}

}  // namespace aios::nn::fs

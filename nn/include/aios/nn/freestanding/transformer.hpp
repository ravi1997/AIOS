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

/// out[j] = x . w[:, j] for w row-major [k, n] (ref::matmul of a [1, k] row). Four columns at a time
/// (M5.79): w[i, j..j+3] is contiguous, so one F4 product x[i] * w[i, j..j+3] feeds four columns, and
/// each of the 16 lane accumulators holds that lane for the four columns. Every column sees the same
/// adds in the same order as dot_strided_scalar (term i into lane (i - begin) % 16, the 8-4-2-1 fold,
/// block totals in order), so each out[j] is bit-identical to the scalar canonical dot. The last
/// n % 4 columns take dot_strided.
inline void matvec(const float* x, std::size_t k, const float* w, std::size_t n, float* out) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index)
    if (k == 0) {  // empty dots are +0; w may be null then, so no pointer arithmetic on it
        for (std::size_t j = 0; j < n; ++j) {
            out[j] = 0.0F;
        }
        return;
    }
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        detail::F4 total = {};
        for (std::size_t begin = 0; begin < k; begin += kBlock) {
            const std::size_t end = k - begin < kBlock ? k : begin + kBlock;
            detail::F4 lane[kLanes] = {};  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
            for (std::size_t i = begin; i < end; ++i) {
                const detail::F4 xi = {x[i], x[i], x[i], x[i]};
                lane[(i - begin) % kLanes] = lane[(i - begin) % kLanes] + (xi * detail::load4(w + (i * n) + j));
            }
            for (std::size_t h = kLanes / 2; h >= 1; h /= 2) {
                for (std::size_t l = 0; l < h; ++l) {
                    lane[l] = lane[l] + lane[l + h];
                }
            }
            total = total + lane[0];
        }
        for (std::size_t c = 0; c < 4; ++c) {
            out[j + c] = canonical_nan(total[c]);
        }
    }
    for (; j < n; ++j) {
        out[j] = dot_strided(x, 1, w + j, n, k);
    }
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index)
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

namespace detail {

/// The step itself, over any weight layout: Model has TransformerRef's configuration fields,
/// embeddings and gains, and its layers' and output matrices are whatever `mv(x, k, w, n, out)`
/// multiplies (out[j] = x . column j of a [k, n] matrix), so the F32 and Q8_0 steps share every
/// other operation and its order.
template <typename Model, typename MatVec>
inline void step_with(const Model& m, float* kv, std::size_t pos, std::uint32_t token, float* work, float* logits,
                      const MatVec& mv) noexcept {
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
        const auto& layer = m.layers[l];
        float* keys = kv + (2 * l * m.max_seq * d);
        float* values = keys + (m.max_seq * d);
        rms_norm(x, layer.attn_gain, d, h);
        mv(h, d, layer.wq, d, q);
        mv(h, d, layer.wk, d, keys + (pos * d));
        mv(h, d, layer.wv, d, values + (pos * d));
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
        mv(heads, d, layer.wo, d, t);
        for (std::size_t c = 0; c < d; ++c) {
            x[c] = x[c] + t[c];
        }
        rms_norm(x, layer.mlp_gain, d, h);
        mv(h, d, layer.w1, m.d_ff, a);
        for (std::size_t i = 0; i < m.d_ff; ++i) {
            a[i] = a[i] * math::sigmoid(a[i]);  // SiLU
        }
        mv(a, m.d_ff, layer.w2, d, t);
        for (std::size_t c = 0; c < d; ++c) {
            x[c] = x[c] + t[c];
        }
    }
    rms_norm(x, m.final_gain, d, h);
    mv(h, d, m.w_out, m.vocab, logits);
}

}  // namespace detail

/// Decodes `token` at position `pos` (0 <= pos < max_seq, token < vocab, positions 0..pos-1 already
/// decoded into kv), writes this position's keys and values and the logits [vocab]. `work` holds
/// step_floats(m) floats; `kv` holds kv_floats(m). Bit-identical to TinyTransformer::step.
inline void step(const TransformerRef& m, float* kv, std::size_t pos, std::uint32_t token, float* work,
                 float* logits) noexcept {
    detail::step_with(
        m, kv, pos, token, work, logits,
        [](const float* x, std::size_t k, const float* w, std::size_t n, float* out) { matvec(x, k, w, n, out); });
}

/// Floats of working memory complete() and complete_k() need, besides kv: one step plus the logits,
/// their softmax and the prompt's logits that complete_k() keeps across alternatives.
[[nodiscard]] constexpr std::size_t complete_floats(const TransformerRef& m) noexcept {
    return step_floats(m) + (3 * m.vocab);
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

/// FNV-1a 64 over the bytes save_model writes for this model (magic, version, kind, config, then
/// each parameter's rank, dims and little-endian floats): equal to model_file_hash of that file, so
/// a freestanding program can check its baked weights are the model it was told about. The window
/// is part of the hash, so hash the full model, not a with_context() view of it.
[[nodiscard]] inline std::uint64_t model_file_hash(const TransformerRef& m) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    auto put = [&h](std::uint64_t v, int bytes) {
        for (int i = 0; i < bytes; ++i) {
            h = (h ^ (v & 0xffU)) * 0x100000001b3ULL;
            v >>= 8U;
        }
    };
    auto tensor = [&](const float* v, std::size_t rows, std::size_t cols) {
        put(rows == 0 ? 1 : 2, 4);
        if (rows != 0) {
            put(rows, 8);
        }
        put(cols, 8);
        const std::size_t n = (rows == 0 ? 1 : rows) * cols;
        for (std::size_t i = 0; i < n; ++i) {
            put(__builtin_bit_cast(std::uint32_t, v[i]), 4);
        }
    };
    constexpr char kMagic[8] = {'A', 'I', 'O', 'S', 'M', 'D', 'L', '\0'};
    for (const char c : kMagic) {
        put(static_cast<std::uint8_t>(c), 1);
    }
    put(1, 4);  // file format version
    put(1, 4);  // kind: TinyTransformer
    const std::size_t config[6] = {m.vocab, m.d_model, m.n_heads, m.d_ff, m.n_layers, m.max_seq};
    for (const std::size_t v : config) {
        put(v, 8);
    }
    const std::size_t d = m.d_model;
    put(2 + (8 * m.n_layers) + 2, 4);  // parameter count
    tensor(m.tok_emb, m.vocab, d);
    tensor(m.pos_emb, m.max_seq, d);
    for (std::size_t l = 0; l < m.n_layers; ++l) {
        const LayerRef& L = m.layers[l];
        tensor(L.attn_gain, 0, d);
        tensor(L.wq, d, d);
        tensor(L.wk, d, d);
        tensor(L.wv, d, d);
        tensor(L.wo, d, d);
        tensor(L.mlp_gain, 0, d);
        tensor(L.w1, d, m.d_ff);
        tensor(L.w2, m.d_ff, d);
    }
    tensor(m.final_gain, 0, d);
    tensor(m.w_out, d, m.vocab);
    return h;
}

/// Whether a model's weights are usable as they are: always for F32 (shapes are implied by the
/// configuration); q8_transformer.hpp's overload checks every Q8_0 matrix shape. complete() and
/// complete_k() refuse, before any step, a model that fails it.
[[nodiscard]] constexpr bool weights_ok(const TransformerRef& /*m*/) noexcept {
    return true;
}

namespace detail {

/// What complete() checks before it runs the model: the shape fits, the prefix leaves room for one
/// more token, and every prefix character is in the alphabet (and is not '\n').
template <typename Model>
[[nodiscard]] inline bool prefix_ok(const Model& m, const char* alphabet, std::size_t alphabet_len, const char* prefix,
                                    std::size_t prefix_len) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    if (!weights_ok(m) || m.max_seq < 3 || prefix_len > m.max_seq - 2 || alphabet_len != m.vocab) {
        return false;
    }
    for (std::size_t i = 0; i < prefix_len; ++i) {
        bool found = false;
        for (std::size_t c = 1; c < alphabet_len; ++c) {
            found = found || alphabet[c] == prefix[i];
        }
        if (!found) {
            return false;
        }
    }
    return true;
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

/// The prompt pass: decodes '\n' and then the prefix into kv from position 0, leaving the logits for
/// the next token in `logits`. Returns the next free position, or 0 for a character outside the
/// alphabet. Counts each model step in *steps.
template <typename Model>
[[nodiscard]] inline std::size_t read_prefix(const Model& m, const char* alphabet, std::size_t alphabet_len,
                                             const char* prefix, std::size_t prefix_len, float* kv, float* work,
                                             float* logits, std::size_t& steps) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    std::size_t pos = 0;
    step(m, kv, pos++, 0, work, logits);  // '\n': a command starts a line
    ++steps;
    for (std::size_t i = 0; i < prefix_len; ++i) {
        std::size_t token = 0;
        for (std::size_t c = 1; c < alphabet_len; ++c) {
            if (alphabet[c] == prefix[i]) {
                token = c;
            }
        }
        if (token == 0) {
            return 0;
        }
        step(m, kv, pos++, static_cast<std::uint32_t>(token), work, logits);
        ++steps;
    }
    return pos;
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

/// The best token of logits[0..vocab) not in skip[0..skip_n) (lowest id on ties; with skip_n == 0
/// that is argmax()), or vocab when every token is skipped.
[[nodiscard]] inline std::size_t best_except(const float* logits, std::size_t vocab, const std::uint32_t* skip,
                                             std::size_t skip_n) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    std::size_t next = vocab;
    for (std::size_t j = 0; j < vocab; ++j) {
        bool skipped = false;
        for (std::size_t s = 0; s < skip_n; ++s) {
            skipped = skipped || skip[s] == j;
        }
        if (!skipped && (next == vocab || logits[j] > logits[next])) {
            next = j;
        }
    }
    return next;
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

/// Greedy continuation from position `pos`, whose logits are in `logits`, starting with token
/// `next`. Writes only kv positions >= pos, so the prompt's entries below pos stay valid for
/// another continuation. Returns the length written to out, or -1 when out is too small.
template <typename Model>
[[nodiscard]] inline long continue_greedy(const Model& m, const char* alphabet, float* kv, float* work, float* logits,
                                          std::size_t pos, std::size_t next, char* out, std::size_t out_cap,
                                          float* confidence, std::size_t& steps) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    float* probs = logits + m.vocab;
    float conf = 1.0F;
    std::size_t len = 0;
    while (true) {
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
        ++steps;
        next = argmax(logits, m.vocab);
    }
    *confidence = conf;
    return static_cast<long>(len);
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

}  // namespace detail

/// Greedy completion of `prefix` (CommandCompleter::complete): token i is alphabet[i], token 0 ('\n')
/// ends a line. Writes the rest of the line to out (at most out_cap chars, no terminator) and the
/// product of the chosen tokens' probabilities to *confidence. Returns the length written, or -1 when
/// the prefix has a '\n' or a character outside the alphabet, is longer than max_seq - 2, or out is
/// too small. kv holds kv_floats(m) floats and work complete_floats(m). Writes the model steps it ran
/// to *steps if given (M5.59), on every return: a refusal reports the steps taken before it.
template <typename Model>
[[nodiscard]] inline long complete(const Model& m, const char* alphabet, std::size_t alphabet_len, const char* prefix,
                                   std::size_t prefix_len, float* kv, float* work, char* out, std::size_t out_cap,
                                   float* confidence, std::size_t* steps = nullptr) noexcept {
    std::size_t counted = 0;
    long n = -1;
    if (weights_ok(m) && m.max_seq >= 3 && prefix_len <= m.max_seq - 2 && alphabet_len == m.vocab) {
        float* logits = work + step_floats(m);  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        const std::size_t pos =
            detail::read_prefix(m, alphabet, alphabet_len, prefix, prefix_len, kv, work, logits, counted);
        if (pos != 0) {
            n = detail::continue_greedy(m, alphabet, kv, work, logits, pos, argmax(logits, m.vocab), out, out_cap,
                                        confidence, counted);
        }
    }
    if (steps != nullptr) {
        *steps = counted;  // refusals included: what this call cost (M5.63)
    }
    return n;
}

/// Most alternatives complete_k() gives (its pick storage is fixed).
inline constexpr std::size_t kMaxTop = 8;

/// CommandCompleter::complete_k: the k best first tokens (lowest id on ties), each continued
/// greedily. Alternative i goes to out + i * out_stride (at most out_stride chars, no terminator),
/// its length to lengths[i] and its confidence to confidences[i]. Returns k, or -1 when complete()
/// would refuse the prefix, an alternative does not fit its slot, or k > min(kMaxTop, vocab).
/// Reads the prefix once (M5.57): a continuation writes only kv positions after the prompt, so each
/// alternative restarts from the prompt's saved logits. Counts the model steps in *steps if given.
template <typename Model>
[[nodiscard]] inline long complete_k(const Model& m, const char* alphabet, std::size_t alphabet_len, const char* prefix,
                                     std::size_t prefix_len, float* kv, float* work, std::size_t k, char* out,
                                     std::size_t out_stride, long* lengths, float* confidences,
                                     std::size_t* steps = nullptr) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
    if (steps != nullptr) {
        *steps = 0;  // every return reports what ran (M5.59 review)
    }
    if (k > kMaxTop || k > m.vocab || !detail::prefix_ok(m, alphabet, alphabet_len, prefix, prefix_len)) {
        return -1;  // checked before any step, so k == 0 refuses what complete() refuses
    }
    std::size_t counted = 0;
    if (k > 0) {
        float* logits = work + step_floats(m);
        float* prompt = logits + (2 * m.vocab);  // the prompt's logits, kept across alternatives
        const std::size_t pos =
            detail::read_prefix(m, alphabet, alphabet_len, prefix, prefix_len, kv, work, logits, counted);
        for (std::size_t j = 0; j < m.vocab; ++j) {
            prompt[j] = logits[j];
        }
        std::uint32_t picked[kMaxTop];  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        for (std::size_t i = 0; i < k; ++i) {
            const std::size_t next = detail::best_except(prompt, m.vocab, picked, i);
            picked[i] = static_cast<std::uint32_t>(next);
            for (std::size_t j = 0; j < m.vocab; ++j) {
                logits[j] = prompt[j];
            }
            const long n = detail::continue_greedy(m, alphabet, kv, work, logits, pos, next, out + (i * out_stride),
                                                   out_stride, confidences + i, counted);
            if (n < 0) {
                if (steps != nullptr) {
                    *steps = counted;
                }
                return -1;
            }
            lengths[i] = n;
        }
    }
    if (steps != nullptr) {
        *steps = counted;
    }
    return static_cast<long>(k);
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
}

}  // namespace aios::nn::fs

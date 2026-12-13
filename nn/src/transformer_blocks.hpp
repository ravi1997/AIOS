#pragma once

// Private to aios::nn: the transformer blocks shared by TinyTransformer (F32 weights) and the quantised
// transformers (Q8_0, Q4_0 weights). Templates over the layer type, so all run the very same arithmetic;
// mm() overloads pick avx2::matmul for an [in, out] Tensor and q8_matmul / q4_matmul for a
// one-output-per-row quantised matrix, which produce identical bits for the same (dequantised) weights. The avx2:: ops
// (roadmap M5.22) fall back to the reference without AVX2 and match it bit for bit, so the pinned model hashes hold on
// every CPU.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>

#include "aios/nn/attention.hpp"
#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/math.hpp"
#include "aios/nn/q4.hpp"
#include "aios/nn/q8.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/tensor.hpp"

namespace aios::nn::detail {

inline constexpr float kNormEps = 1e-5F;

inline Tensor mm(const Tensor& a, const Tensor& b) {
    auto r = avx2::matmul(a, b);
    if (!r) {
        throw std::logic_error("aios::nn::TinyTransformer: internal shape mismatch");
    }
    return *std::move(r);
}

inline Tensor mm(const Tensor& a, const Q8Matrix& w_t) {
    auto r = avx2::q8_matmul(a, w_t);
    if (!r) {
        throw std::logic_error("aios::nn::Q8Transformer: internal shape mismatch");
    }
    return *std::move(r);
}

// TODO(roadmap M5.30c): avx2::q4_matmul.
inline Tensor mm(const Tensor& a, const Q4Matrix& w_t) {
    auto r = q4_matmul(a, w_t);
    if (!r) {
        throw std::logic_error("aios::nn::Q4Transformer: internal shape mismatch");
    }
    return *std::move(r);
}

inline void add_in_place(Tensor& x, const Tensor& y) {
    for (std::size_t i = 0; i < x.numel(); ++i) {
        x.data()[i] = x.data()[i] + y.data()[i];
    }
}

/// Columns [first, first + n) of a rank-2 tensor.
inline Tensor columns(const Tensor& x, std::size_t first, std::size_t n) {
    Tensor out(Shape{x.shape()[0], n});
    for (std::size_t r = 0; r < x.shape()[0]; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            out.at(r, c) = x.at(r, first + c);
        }
    }
    return out;
}

template <class Layer>
Tensor attention_block(const Tensor& x, const Layer& layer, std::size_t n_heads) {
    const Tensor h = avx2::rms_norm_rows(x, layer.attn_gain, kNormEps);
    const Tensor q = mm(h, layer.wq);
    const Tensor k = mm(h, layer.wk);
    const Tensor v = mm(h, layer.wv);
    const std::size_t d = x.shape()[1];
    const std::size_t dh = d / n_heads;
    Tensor heads(x.shape());
    for (std::size_t head = 0; head < n_heads; ++head) {
        const std::size_t first = head * dh;
        const Tensor o = avx2::causal_attention(columns(q, first, dh), columns(k, first, dh), columns(v, first, dh));
        for (std::size_t r = 0; r < o.shape()[0]; ++r) {
            for (std::size_t c = 0; c < dh; ++c) {
                heads.at(r, first + c) = o.at(r, c);
            }
        }
    }
    return mm(heads, layer.wo);
}

template <class Layer>
Tensor mlp_block(const Tensor& x, const Layer& layer) {
    Tensor a = mm(avx2::rms_norm_rows(x, layer.mlp_gain, kNormEps), layer.w1);
    for (float& v : a.data()) {
        v = v * math::sigmoid(v);  // SiLU
    }
    return mm(a, layer.w2);
}

/// Arg-max over a logits row, lowest index on ties.
inline std::uint32_t argmax_row(const Tensor& logits, std::size_t row) {
    std::uint32_t best = 0;
    for (std::uint32_t c = 1; c < logits.shape()[1]; ++c) {
        if (logits.at(row, c) > logits.at(row, best)) {
            best = c;
        }
    }
    return best;
}

/// Logits [tokens.size(), vocab] for tokens already checked against vocab and max_seq.
template <class Layer, class Out>
Tensor forward_pass(std::span<const std::uint32_t> tokens, const Tensor& tok_emb, const Tensor& pos_emb,
                    std::span<const Layer> layers, const Tensor& final_gain, const Out& w_out, std::size_t n_heads) {
    const std::size_t t = tokens.size();
    const std::size_t d = tok_emb.shape()[1];
    Tensor x(Shape{t, d});
    for (std::size_t i = 0; i < t; ++i) {
        for (std::size_t c = 0; c < d; ++c) {
            x.at(i, c) = tok_emb.at(tokens[i], c) + pos_emb.at(i, c);
        }
    }
    for (const Layer& layer : layers) {
        add_in_place(x, attention_block(x, layer, n_heads));
        add_in_place(x, mlp_block(x, layer));
    }
    return mm(avx2::rms_norm_rows(x, final_gain, kNormEps), w_out);
}

/// Process-unique ids for freshly built or loaded weights, shared by every model type, so a KvCache is
/// bound to exactly one set of weights. Never part of any output, so replay is unaffected.
std::uint64_t next_weights_id();

/// One query row against cached keys/values 0..n-1 of one head. Uses the same dot, scale, softmax and
/// matmul as causal_attention, whose masked entries only add exact zeros, so the bits match.
inline Tensor attend_one(std::span<const float> q, const Tensor& k, const Tensor& v, std::size_t first, std::size_t dh,
                         std::size_t n) {
    const float scale = 1.0F / std::sqrt(static_cast<float>(dh));
    Tensor scores(Shape{1, n});
    Tensor vh(Shape{n, dh});
    for (std::size_t j = 0; j < n; ++j) {
        scores.at(0, j) = avx2::dot(q, k.data().subspan((j * k.shape()[1]) + first, dh)) * scale;
        for (std::size_t c = 0; c < dh; ++c) {
            vh.at(j, c) = v.at(j, first + c);
        }
    }
    return mm(avx2::softmax_rows(scores), vh);
}

/// Decodes `token` at position `pos` against per-layer key/value caches ([capacity, d_model] each, rows
/// 0..pos-1 filled), writes row pos of each and returns the logits [1, vocab]: bit-identical to row pos of
/// forward_pass over the whole sequence. The caller has checked the token, the position and the cache.
template <class Layer, class Out>
Tensor step_pass(std::span<Tensor> k_cache, std::span<Tensor> v_cache, std::size_t pos, std::uint32_t token,
                 const Tensor& tok_emb, const Tensor& pos_emb, std::span<const Layer> layers, const Tensor& final_gain,
                 const Out& w_out, std::size_t n_heads) {
    const std::size_t d = tok_emb.shape()[1];
    Tensor x(Shape{1, d});
    for (std::size_t c = 0; c < d; ++c) {
        x.at(0, c) = tok_emb.at(token, c) + pos_emb.at(pos, c);
    }
    const std::size_t dh = d / n_heads;
    for (std::size_t l = 0; l < layers.size(); ++l) {
        const Layer& layer = layers[l];
        const Tensor h = avx2::rms_norm_rows(x, layer.attn_gain, kNormEps);
        const Tensor q = mm(h, layer.wq);
        const Tensor k = mm(h, layer.wk);
        const Tensor v = mm(h, layer.wv);
        for (std::size_t c = 0; c < d; ++c) {
            k_cache[l].at(pos, c) = k.at(0, c);
            v_cache[l].at(pos, c) = v.at(0, c);
        }
        Tensor heads(Shape{1, d});
        for (std::size_t head = 0; head < n_heads; ++head) {
            const std::size_t first = head * dh;
            const Tensor o = attend_one(q.data().subspan(first, dh), k_cache[l], v_cache[l], first, dh, pos + 1);
            for (std::size_t c = 0; c < dh; ++c) {
                heads.at(0, first + c) = o.at(0, c);
            }
        }
        add_in_place(x, mm(heads, layer.wo));
        add_in_place(x, mlp_block(x, layer));
    }
    return mm(avx2::rms_norm_rows(x, final_gain, kNormEps), w_out);
}

}  // namespace aios::nn::detail

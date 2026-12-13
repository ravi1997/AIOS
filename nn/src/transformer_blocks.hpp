#pragma once

// Private to aios::nn: the transformer blocks shared by TinyTransformer (F32 weights) and Q8Transformer
// (Q8_0 weights). Templates over the layer type, so both run the very same arithmetic; mm() overloads
// pick avx2::matmul for an [in, out] Tensor and q8_matmul for a one-output-per-row Q8Matrix, which
// produce identical bits for the same (dequantised) weights. The avx2:: ops (roadmap M5.22) fall back to
// the reference without AVX2 and match it bit for bit, so the pinned model hashes hold on every CPU.

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>

#include "aios/nn/attention.hpp"
#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/math.hpp"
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
    auto r = q8_matmul(a, w_t);
    if (!r) {
        throw std::logic_error("aios::nn::Q8Transformer: internal shape mismatch");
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

}  // namespace aios::nn::detail

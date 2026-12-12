#include "aios/nn/transformer_grad.hpp"

#include <stdexcept>

#include "aios/nn/attention.hpp"
#include "aios/nn/attention_grad.hpp"
#include "aios/nn/math.hpp"
#include "aios/nn/reduce.hpp"
#include "aios/nn/reference_ops.hpp"
#include "transformer_blocks.hpp"

namespace aios::nn {
namespace {

using detail::add_in_place;
using detail::columns;
using detail::kNormEps;
using detail::mm;

/// Everything one block's backward pass needs from its forward pass.
struct LayerCache {
    Tensor x_in{Shape{}};   ///< input of the block
    Tensor h1{Shape{}};     ///< rms_norm(x_in, attn_gain)
    Tensor q{Shape{}};      ///< h1 wq
    Tensor k{Shape{}};      ///< h1 wk
    Tensor v{Shape{}};      ///< h1 wv
    Tensor heads{Shape{}};  ///< concatenated head outputs
    Tensor x_mid{Shape{}};  ///< x_in + heads wo
    Tensor h2{Shape{}};     ///< rms_norm(x_mid, mlp_gain)
    Tensor u{Shape{}};      ///< h2 w1
    Tensor s{Shape{}};      ///< silu(u)
};

Tensor tr(const Tensor& a) {
    return ref::transpose(a).value();
}

/// dY -> (dA, dW) for Y = A W: dA = dY W^T, dW = A^T dY.
void matmul_backward(const Tensor& a, const Tensor& w, const Tensor& dy, Tensor& da, Tensor& dw) {
    da = mm(dy, tr(w));
    dw = mm(tr(a), dy);
}

void add_into(Tensor& acc, const Tensor& t) {
    add_in_place(acc, t);
}

void put_columns(Tensor& dst, const Tensor& src, std::size_t first) {
    for (std::size_t r = 0; r < src.shape()[0]; ++r) {
        for (std::size_t c = 0; c < src.shape()[1]; ++c) {
            dst.at(r, first + c) = src.at(r, c);
        }
    }
}

}  // namespace

float cross_entropy(const Tensor& logits, std::span<const std::uint32_t> targets) {
    if (logits.shape().rank() != 2 || targets.empty() || logits.shape()[0] != targets.size()) {
        throw std::invalid_argument("aios::nn::cross_entropy: logits must be [targets, vocab]");
    }
    const Tensor p = ref::softmax_rows(logits);
    std::vector<float> terms(targets.size());
    for (std::size_t i = 0; i < targets.size(); ++i) {
        if (targets[i] >= logits.shape()[1]) {
            throw std::invalid_argument("aios::nn::cross_entropy: target out of range");
        }
        terms[i] = -math::log(p.at(i, targets[i]));
    }
    return ref::sum(std::span<const float>(terms)) / static_cast<float>(targets.size());
}

TransformerGrad loss_and_gradients(const TinyTransformer& model, std::span<const std::uint32_t> tokens,
                                   std::span<const std::uint32_t> targets) {
    const TransformerConfig& c = model.config();
    if (tokens.empty() || tokens.size() > c.max_seq || targets.size() != tokens.size()) {
        throw std::invalid_argument("aios::nn::loss_and_gradients: need 1..max_seq tokens and one target each");
    }
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] >= c.vocab || targets[i] >= c.vocab) {
            throw std::invalid_argument("aios::nn::loss_and_gradients: token or target out of range");
        }
    }
    const std::vector<const Tensor*> p = model.parameters();
    const Tensor& tok_emb = *p[0];
    const Tensor& pos_emb = *p[1];
    const auto layer = [&p](std::size_t l, std::size_t i) -> const Tensor& { return *p[2 + (8 * l) + i]; };
    const Tensor& final_gain = *p[p.size() - 2];
    const Tensor& w_out = *p[p.size() - 1];
    const std::size_t t = tokens.size();
    const std::size_t d = c.d_model;
    const std::size_t dh = d / c.n_heads;

    // Forward, keeping activations; the same operations in the same order as TinyTransformer::forward.
    Tensor x(Shape{t, d});
    for (std::size_t i = 0; i < t; ++i) {
        for (std::size_t col = 0; col < d; ++col) {
            x.at(i, col) = tok_emb.at(tokens[i], col) + pos_emb.at(i, col);
        }
    }
    std::vector<LayerCache> caches(c.n_layers);
    for (std::size_t l = 0; l < c.n_layers; ++l) {
        LayerCache& k = caches[l];
        k.x_in = x;
        k.h1 = ref::rms_norm_rows(x, layer(l, 0), kNormEps);
        k.q = mm(k.h1, layer(l, 1));
        k.k = mm(k.h1, layer(l, 2));
        k.v = mm(k.h1, layer(l, 3));
        k.heads = Tensor(Shape{t, d});
        for (std::size_t h = 0; h < c.n_heads; ++h) {
            const std::size_t first = h * dh;
            put_columns(
                k.heads,
                ref::causal_attention(columns(k.q, first, dh), columns(k.k, first, dh), columns(k.v, first, dh)),
                first);
        }
        add_in_place(x, mm(k.heads, layer(l, 4)));
        k.x_mid = x;
        k.h2 = ref::rms_norm_rows(x, layer(l, 5), kNormEps);
        k.u = mm(k.h2, layer(l, 6));
        k.s = k.u;
        for (float& v : k.s.data()) {
            v = v * math::sigmoid(v);  // SiLU
        }
        add_in_place(x, mm(k.s, layer(l, 7)));
    }
    const Tensor hf = ref::rms_norm_rows(x, final_gain, kNormEps);
    const Tensor logits = mm(hf, w_out);

    TransformerGrad out;
    out.loss = cross_entropy(logits, targets);
    out.grads.reserve(p.size());
    for (const Tensor* param : p) {
        out.grads.emplace_back(param->shape());
    }
    const auto grad = [&out](std::size_t i) -> Tensor& { return out.grads[i]; };
    const auto lgrad = [&out](std::size_t l, std::size_t i) -> Tensor& { return out.grads[2 + (8 * l) + i]; };

    // d loss / d logits = (softmax - onehot) / t.
    Tensor dlogits = ref::softmax_rows(logits);
    const float inv_t = 1.0F / static_cast<float>(t);
    for (std::size_t i = 0; i < t; ++i) {
        dlogits.at(i, targets[i]) = dlogits.at(i, targets[i]) - 1.0F;
    }
    for (float& v : dlogits.data()) {
        v = v * inv_t;
    }
    Tensor dhf(Shape{});
    matmul_backward(hf, w_out, dlogits, dhf, grad(p.size() - 1));
    auto fn = ref::rms_norm_rows_backward(x, final_gain, kNormEps, dhf);
    grad(p.size() - 2) = std::move(fn.dgain);
    Tensor dx = std::move(fn.dx);

    for (std::size_t l = c.n_layers; l-- > 0;) {
        const LayerCache& k = caches[l];
        // MLP: x_out = x_mid + silu(h2 w1) w2
        Tensor ds(Shape{});
        matmul_backward(k.s, layer(l, 7), dx, ds, lgrad(l, 7));
        Tensor dh2(Shape{});
        matmul_backward(k.h2, layer(l, 6), ref::silu_backward(k.u, ds), dh2, lgrad(l, 6));
        auto n2 = ref::rms_norm_rows_backward(k.x_mid, layer(l, 5), kNormEps, dh2);
        lgrad(l, 5) = std::move(n2.dgain);
        add_into(dx, n2.dx);
        // Attention: x_mid = x_in + heads wo
        Tensor dheads(Shape{});
        matmul_backward(k.heads, layer(l, 4), dx, dheads, lgrad(l, 4));
        Tensor dq(Shape{t, d});
        Tensor dk(Shape{t, d});
        Tensor dv(Shape{t, d});
        for (std::size_t h = 0; h < c.n_heads; ++h) {
            const std::size_t first = h * dh;
            const auto g = ref::causal_attention_backward(columns(k.q, first, dh), columns(k.k, first, dh),
                                                          columns(k.v, first, dh), columns(dheads, first, dh));
            put_columns(dq, g.dq, first);
            put_columns(dk, g.dk, first);
            put_columns(dv, g.dv, first);
        }
        Tensor dh1(Shape{});
        matmul_backward(k.h1, layer(l, 1), dq, dh1, lgrad(l, 1));
        Tensor part(Shape{});
        matmul_backward(k.h1, layer(l, 2), dk, part, lgrad(l, 2));
        add_into(dh1, part);
        matmul_backward(k.h1, layer(l, 3), dv, part, lgrad(l, 3));
        add_into(dh1, part);
        auto n1 = ref::rms_norm_rows_backward(k.x_in, layer(l, 0), kNormEps, dh1);
        lgrad(l, 0) = std::move(n1.dgain);
        add_into(dx, n1.dx);
    }
    // Embeddings: each position's gradient goes to its position row and, in ascending position order,
    // to its token's row (a token that repeats accumulates).
    for (std::size_t i = 0; i < t; ++i) {
        for (std::size_t col = 0; col < d; ++col) {
            grad(1).at(i, col) = dx.at(i, col);
            grad(0).at(tokens[i], col) = grad(0).at(tokens[i], col) + dx.at(i, col);
        }
    }
    return out;
}

}  // namespace aios::nn

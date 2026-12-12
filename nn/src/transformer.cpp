#include "aios/nn/transformer.hpp"

#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "aios/nn/attention.hpp"
#include "aios/nn/math.hpp"
#include "aios/nn/reduce.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/rng.hpp"

namespace aios::nn {

namespace {

constexpr float kNormEps = 1e-5F;

Tensor uniform(Shape shape, float limit, SplitMix64& rng) {
    Tensor t(shape);
    for (float& v : t.data()) {
        v = ((2.0F * rng.uniform()) - 1.0F) * limit;
    }
    return t;
}

/// Glorot-uniform limit; sqrt is correctly rounded, so as deterministic as + and *.
float glorot(std::size_t in, std::size_t out) {
    return std::sqrt(6.0F / static_cast<float>(in + out));
}

Tensor ones(std::size_t n) {
    Tensor t(Shape{n});
    for (float& v : t.data()) {
        v = 1.0F;
    }
    return t;
}

Tensor mm(const Tensor& a, const Tensor& b) {
    auto r = ref::matmul(a, b);
    if (!r) {
        throw std::logic_error("aios::nn::TinyTransformer: internal shape mismatch");
    }
    return *std::move(r);
}

void add_in_place(Tensor& x, const Tensor& y) {
    for (std::size_t i = 0; i < x.numel(); ++i) {
        x.data()[i] = x.data()[i] + y.data()[i];
    }
}

/// Columns [first, first + n) of a rank-2 tensor.
Tensor columns(const Tensor& x, std::size_t first, std::size_t n) {
    Tensor out(Shape{x.shape()[0], n});
    for (std::size_t r = 0; r < x.shape()[0]; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            out.at(r, c) = x.at(r, first + c);
        }
    }
    return out;
}

Tensor attention_block(const Tensor& x, const TransformerLayer& layer, std::size_t n_heads) {
    const Tensor h = ref::rms_norm_rows(x, layer.attn_gain, kNormEps);
    const Tensor q = mm(h, layer.wq);
    const Tensor k = mm(h, layer.wk);
    const Tensor v = mm(h, layer.wv);
    const std::size_t d = x.shape()[1];
    const std::size_t dh = d / n_heads;
    Tensor heads(x.shape());
    for (std::size_t head = 0; head < n_heads; ++head) {
        const std::size_t first = head * dh;
        const Tensor o = ref::causal_attention(columns(q, first, dh), columns(k, first, dh), columns(v, first, dh));
        for (std::size_t r = 0; r < o.shape()[0]; ++r) {
            for (std::size_t c = 0; c < dh; ++c) {
                heads.at(r, first + c) = o.at(r, c);
            }
        }
    }
    return mm(heads, layer.wo);
}

Tensor mlp_block(const Tensor& x, const TransformerLayer& layer) {
    Tensor a = mm(ref::rms_norm_rows(x, layer.mlp_gain, kNormEps), layer.w1);
    for (float& v : a.data()) {
        v = v * math::sigmoid(v);  // SiLU
    }
    return mm(a, layer.w2);
}

/// Arg-max over a logits row, lowest index on ties.
std::uint32_t argmax_row(const Tensor& logits, std::size_t row) {
    std::uint32_t best = 0;
    for (std::uint32_t c = 1; c < logits.shape()[1]; ++c) {
        if (logits.at(row, c) > logits.at(row, best)) {
            best = c;
        }
    }
    return best;
}

/// One query row against cached keys/values 0..n-1 of one head. Uses the same dot, scale, softmax and
/// matmul as ref::causal_attention, whose masked entries only add exact zeros, so the bits match.
Tensor attend_one(std::span<const float> q, const Tensor& k, const Tensor& v, std::size_t first, std::size_t dh,
                  std::size_t n) {
    const float scale = 1.0F / std::sqrt(static_cast<float>(dh));
    Tensor scores(Shape{1, n});
    Tensor vh(Shape{n, dh});
    for (std::size_t j = 0; j < n; ++j) {
        scores.at(0, j) = ref::dot(q, k.data().subspan((j * k.shape()[1]) + first, dh)) * scale;
        for (std::size_t c = 0; c < dh; ++c) {
            vh.at(j, c) = v.at(j, first + c);
        }
    }
    return mm(ref::softmax_rows(scores), vh);
}

}  // namespace

namespace {

/// Process-unique ids for freshly built weights. Never part of any output, so replay is unaffected.
std::uint64_t next_weights_id() {
    static std::atomic<std::uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

}  // namespace

KvCache::KvCache(std::size_t layers, std::size_t capacity, std::size_t d_model, std::uint64_t owner)
    : capacity_(capacity), bytes_(2 * layers * capacity * d_model * sizeof(float)), owner_(owner) {
    for (std::size_t l = 0; l < layers; ++l) {
        k_.emplace_back(Shape{capacity, d_model});
        v_.emplace_back(Shape{capacity, d_model});
    }
}

std::vector<const Tensor*> TinyTransformer::parameters() const {
    std::vector<const Tensor*> out{&tok_emb_, &pos_emb_};
    for (const TransformerLayer& l : layers_) {
        out.insert(out.end(), {&l.attn_gain, &l.wq, &l.wk, &l.wv, &l.wo, &l.mlp_gain, &l.w1, &l.w2});
    }
    out.insert(out.end(), {&final_gain_, &w_out_});
    return out;
}

std::vector<Tensor*> TinyTransformer::mutable_parameters() {
    weights_id_ = next_weights_id();  // the weights may change: caches made before must be refused
    std::vector<Tensor*> out{&tok_emb_, &pos_emb_};
    for (TransformerLayer& l : layers_) {
        out.insert(out.end(), {&l.attn_gain, &l.wq, &l.wk, &l.wv, &l.wo, &l.mlp_gain, &l.w1, &l.w2});
    }
    out.insert(out.end(), {&final_gain_, &w_out_});
    return out;
}

KvCache TinyTransformer::make_cache() const {
    return {config_.n_layers, config_.max_seq, config_.d_model, weights_id_};
}

Tensor TinyTransformer::step(KvCache& cache, std::uint32_t token) const {
    const std::size_t d = config_.d_model;
    if (cache.owner_ != weights_id_ || cache.k_.size() != config_.n_layers || cache.capacity_ != config_.max_seq ||
        cache.k_.front().shape() != Shape{config_.max_seq, d}) {
        throw std::invalid_argument("aios::nn::TinyTransformer: cache belongs to another model");
    }
    if (token >= config_.vocab) {
        throw std::invalid_argument("aios::nn::TinyTransformer: token id out of range");
    }
    const std::size_t pos = cache.len_;
    if (pos >= cache.capacity_) {
        throw std::length_error("aios::nn::TinyTransformer: KV cache is full");
    }
    Tensor x(Shape{1, d});
    for (std::size_t c = 0; c < d; ++c) {
        x.at(0, c) = tok_emb_.at(token, c) + pos_emb_.at(pos, c);
    }
    const std::size_t dh = d / config_.n_heads;
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        const TransformerLayer& layer = layers_[l];
        const Tensor h = ref::rms_norm_rows(x, layer.attn_gain, kNormEps);
        const Tensor q = mm(h, layer.wq);
        const Tensor k = mm(h, layer.wk);
        const Tensor v = mm(h, layer.wv);
        for (std::size_t c = 0; c < d; ++c) {
            cache.k_[l].at(pos, c) = k.at(0, c);
            cache.v_[l].at(pos, c) = v.at(0, c);
        }
        Tensor heads(Shape{1, d});
        for (std::size_t head = 0; head < config_.n_heads; ++head) {
            const std::size_t first = head * dh;
            const Tensor o = attend_one(q.data().subspan(first, dh), cache.k_[l], cache.v_[l], first, dh, pos + 1);
            for (std::size_t c = 0; c < dh; ++c) {
                heads.at(0, first + c) = o.at(0, c);
            }
        }
        add_in_place(x, mm(heads, layer.wo));
        add_in_place(x, mlp_block(x, layer));
    }
    cache.len_ = pos + 1;
    return mm(ref::rms_norm_rows(x, final_gain_, kNormEps), w_out_);
}

std::vector<std::uint32_t> TinyTransformer::generate_cached(std::span<const std::uint32_t> prompt,
                                                            std::size_t n) const {
    check_tokens(prompt);  // same up-front rules as generate()
    std::vector<std::uint32_t> seq(prompt.begin(), prompt.end());
    const std::size_t room = config_.max_seq - seq.size();
    const std::size_t todo = n < room ? n : room;
    if (todo == 0) {
        return seq;  // nothing to generate: no cache, no decoding
    }
    KvCache cache = make_cache();
    Tensor logits(Shape{1, config_.vocab});
    for (const std::uint32_t t : prompt) {
        logits = step(cache, t);
    }
    for (std::size_t i = 0; i < todo; ++i) {
        const std::uint32_t next = argmax_row(logits, 0);
        seq.push_back(next);
        if (i + 1 < todo) {
            logits = step(cache, next);  // only decode a token whose logits will be used
        }
    }
    return seq;
}

TinyTransformer::TinyTransformer(const TransformerConfig& config, std::uint64_t seed)
    : config_(config), weights_id_(next_weights_id()) {
    const auto& c = config;
    if (c.vocab == 0 || c.d_model == 0 || c.n_heads == 0 || c.d_ff == 0 || c.n_layers == 0 || c.max_seq == 0) {
        throw std::invalid_argument("aios::nn::TinyTransformer: every size must be positive");
    }
    if (c.d_model % c.n_heads != 0) {
        throw std::invalid_argument("aios::nn::TinyTransformer: n_heads must divide d_model");
    }
    SplitMix64 rng(seed);
    tok_emb_ = uniform(Shape{c.vocab, c.d_model}, 1.0F, rng);
    pos_emb_ = uniform(Shape{c.max_seq, c.d_model}, 1.0F, rng);
    const float lim_dd = glorot(c.d_model, c.d_model);
    for (std::size_t l = 0; l < c.n_layers; ++l) {
        TransformerLayer layer;
        layer.attn_gain = ones(c.d_model);
        layer.wq = uniform(Shape{c.d_model, c.d_model}, lim_dd, rng);
        layer.wk = uniform(Shape{c.d_model, c.d_model}, lim_dd, rng);
        layer.wv = uniform(Shape{c.d_model, c.d_model}, lim_dd, rng);
        layer.wo = uniform(Shape{c.d_model, c.d_model}, lim_dd, rng);
        layer.mlp_gain = ones(c.d_model);
        layer.w1 = uniform(Shape{c.d_model, c.d_ff}, glorot(c.d_model, c.d_ff), rng);
        layer.w2 = uniform(Shape{c.d_ff, c.d_model}, glorot(c.d_ff, c.d_model), rng);
        layers_.push_back(std::move(layer));
    }
    final_gain_ = ones(c.d_model);
    w_out_ = uniform(Shape{c.d_model, c.vocab}, glorot(c.d_model, c.vocab), rng);
}

void TinyTransformer::check_tokens(std::span<const std::uint32_t> tokens) const {
    if (tokens.empty() || tokens.size() > config_.max_seq) {
        throw std::invalid_argument("aios::nn::TinyTransformer: sequence length must be in [1, max_seq]");
    }
    for (const std::uint32_t tok : tokens) {
        if (tok >= config_.vocab) {
            throw std::invalid_argument("aios::nn::TinyTransformer: token id out of range");
        }
    }
}

Tensor TinyTransformer::forward(std::span<const std::uint32_t> tokens) const {
    check_tokens(tokens);
    const std::size_t t = tokens.size();
    const std::size_t d = config_.d_model;
    Tensor x(Shape{t, d});
    for (std::size_t i = 0; i < t; ++i) {
        for (std::size_t c = 0; c < d; ++c) {
            x.at(i, c) = tok_emb_.at(tokens[i], c) + pos_emb_.at(i, c);
        }
    }
    for (const TransformerLayer& layer : layers_) {
        add_in_place(x, attention_block(x, layer, config_.n_heads));
        add_in_place(x, mlp_block(x, layer));
    }
    return mm(ref::rms_norm_rows(x, final_gain_, kNormEps), w_out_);
}

std::vector<std::uint32_t> TinyTransformer::generate(std::span<const std::uint32_t> prompt, std::size_t n) const {
    check_tokens(prompt);  // even when no step runs, so rejection never depends on n
    std::vector<std::uint32_t> seq(prompt.begin(), prompt.end());
    for (std::size_t step = 0; step < n && seq.size() < config_.max_seq; ++step) {
        const Tensor logits = forward(seq);
        seq.push_back(argmax_row(logits, seq.size() - 1));
    }
    return seq;
}

}  // namespace aios::nn

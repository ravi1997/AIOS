#include "aios/nn/transformer.hpp"

#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "aios/nn/attention.hpp"
#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/math.hpp"
#include "aios/nn/reduce.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/rng.hpp"
#include "transformer_blocks.hpp"

namespace aios::nn {

namespace {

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

using detail::argmax_row;

}  // namespace

namespace detail {

std::uint64_t next_weights_id() {
    static std::atomic<std::uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

}  // namespace detail

using detail::next_weights_id;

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
    Tensor logits =
        detail::step_pass(std::span<Tensor>(cache.k_), std::span<Tensor>(cache.v_), pos, token, tok_emb_, pos_emb_,
                          std::span<const TransformerLayer>(layers_), final_gain_, w_out_, config_.n_heads);
    cache.len_ = pos + 1;
    return logits;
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
    return detail::forward_pass(tokens, tok_emb_, pos_emb_, std::span<const TransformerLayer>(layers_), final_gain_,
                                w_out_, config_.n_heads);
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

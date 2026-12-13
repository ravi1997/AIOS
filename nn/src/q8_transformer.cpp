#include "aios/nn/q8_transformer.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "transformer_blocks.hpp"

namespace aios::nn {

Q8Transformer::Q8Transformer() : weights_id_(detail::next_weights_id()) {}

void Q8Transformer::check_tokens(std::span<const std::uint32_t> tokens) const {
    if (tokens.empty() || tokens.size() > config_.max_seq) {
        throw std::invalid_argument("aios::nn::Q8Transformer: sequence length must be in [1, max_seq]");
    }
    for (const std::uint32_t tok : tokens) {
        if (tok >= config_.vocab) {
            throw std::invalid_argument("aios::nn::Q8Transformer: token id out of range");
        }
    }
}

Tensor Q8Transformer::forward(std::span<const std::uint32_t> tokens) const {
    check_tokens(tokens);
    return detail::forward_pass(tokens, tok_emb_, pos_emb_, std::span<const Q8TransformerLayer>(layers_), final_gain_,
                                w_out_, config_.n_heads);
}

std::vector<std::uint32_t> Q8Transformer::generate(std::span<const std::uint32_t> prompt, std::size_t n) const {
    check_tokens(prompt);  // even when no step runs, so rejection never depends on n
    std::vector<std::uint32_t> seq(prompt.begin(), prompt.end());
    for (std::size_t step = 0; step < n && seq.size() < config_.max_seq; ++step) {
        const Tensor logits = forward(seq);
        seq.push_back(detail::argmax_row(logits, seq.size() - 1));
    }
    return seq;
}

KvCache Q8Transformer::make_cache() const {
    return {config_.n_layers, config_.max_seq, config_.d_model, weights_id_};
}

Tensor Q8Transformer::step(KvCache& cache, std::uint32_t token) const {
    const std::size_t d = config_.d_model;
    if (cache.owner_ != weights_id_ || cache.k_.size() != config_.n_layers || cache.capacity_ != config_.max_seq ||
        cache.k_.front().shape() != Shape{config_.max_seq, d}) {
        throw std::invalid_argument("aios::nn::Q8Transformer: cache belongs to another model");
    }
    if (token >= config_.vocab) {
        throw std::invalid_argument("aios::nn::Q8Transformer: token id out of range");
    }
    const std::size_t pos = cache.len_;
    if (pos >= cache.capacity_) {
        throw std::length_error("aios::nn::Q8Transformer: KV cache is full");
    }
    Tensor logits =
        detail::step_pass(std::span<Tensor>(cache.k_), std::span<Tensor>(cache.v_), pos, token, tok_emb_, pos_emb_,
                          std::span<const Q8TransformerLayer>(layers_), final_gain_, w_out_, config_.n_heads);
    cache.len_ = pos + 1;
    return logits;
}

std::vector<std::uint32_t> Q8Transformer::generate_cached(std::span<const std::uint32_t> prompt, std::size_t n) const {
    check_tokens(prompt);  // same up-front rules as generate()
    std::vector<std::uint32_t> seq(prompt.begin(), prompt.end());
    const std::size_t room = config_.max_seq - seq.size();
    const std::size_t todo = n < room ? n : room;
    if (todo == 0) {
        return seq;
    }
    KvCache cache = make_cache();
    Tensor logits(Shape{1, config_.vocab});
    for (const std::uint32_t t : prompt) {
        logits = step(cache, t);
    }
    for (std::size_t i = 0; i < todo; ++i) {
        const std::uint32_t next = detail::argmax_row(logits, 0);
        seq.push_back(next);
        if (i + 1 < todo) {
            logits = step(cache, next);
        }
    }
    return seq;
}

std::size_t Q8Transformer::weight_bytes() const noexcept {
    const auto q8 = [](const Q8Matrix& w) { return (w.scales.size() * 2) + w.values.size(); };
    std::size_t n = 4 * (tok_emb_.numel() + pos_emb_.numel() + final_gain_.numel());
    for (const Q8TransformerLayer& l : layers_) {
        n += 4 * (l.attn_gain.numel() + l.mlp_gain.numel());
        n += q8(l.wq) + q8(l.wk) + q8(l.wv) + q8(l.wo) + q8(l.w1) + q8(l.w2);
    }
    return n + q8(w_out_);
}

}  // namespace aios::nn

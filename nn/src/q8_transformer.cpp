#include "aios/nn/q8_transformer.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "transformer_blocks.hpp"

namespace aios::nn {

namespace {

std::size_t storage_bytes(const Q8Matrix& w) noexcept {
    return (w.scales.size() * 2) + w.values.size();
}
std::size_t storage_bytes(const Q4Matrix& w) noexcept {
    return (w.scales.size() * 2) + w.quants.size();
}

}  // namespace

template <typename M>
QuantizedTransformer<M>::QuantizedTransformer() : weights_id_(detail::next_weights_id()) {}

template <typename M>
void QuantizedTransformer<M>::check_tokens(std::span<const std::uint32_t> tokens) const {
    if (tokens.empty() || tokens.size() > config_.max_seq) {
        throw std::invalid_argument("aios::nn::QuantizedTransformer: sequence length must be in [1, max_seq]");
    }
    for (const std::uint32_t tok : tokens) {
        if (tok >= config_.vocab) {
            throw std::invalid_argument("aios::nn::QuantizedTransformer: token id out of range");
        }
    }
}

template <typename M>
Tensor QuantizedTransformer<M>::forward(std::span<const std::uint32_t> tokens) const {
    check_tokens(tokens);
    return detail::forward_pass(tokens, tok_emb_, pos_emb_, std::span<const QuantizedLayer<M>>(layers_), final_gain_,
                                w_out_, config_.n_heads);
}

template <typename M>
std::vector<std::uint32_t> QuantizedTransformer<M>::generate(std::span<const std::uint32_t> prompt,
                                                             std::size_t n) const {
    check_tokens(prompt);  // even when no step runs, so rejection never depends on n
    std::vector<std::uint32_t> seq(prompt.begin(), prompt.end());
    for (std::size_t step = 0; step < n && seq.size() < config_.max_seq; ++step) {
        const Tensor logits = forward(seq);
        seq.push_back(detail::argmax_row(logits, seq.size() - 1));
    }
    return seq;
}

template <typename M>
KvCache QuantizedTransformer<M>::make_cache() const {
    return {config_.n_layers, config_.max_seq, config_.d_model, weights_id_};
}

template <typename M>
Tensor QuantizedTransformer<M>::step(KvCache& cache, std::uint32_t token) const {
    const std::size_t d = config_.d_model;
    if (cache.owner_ != weights_id_ || cache.k_.size() != config_.n_layers || cache.capacity_ != config_.max_seq ||
        cache.k_.front().shape() != Shape{config_.max_seq, d}) {
        throw std::invalid_argument("aios::nn::QuantizedTransformer: cache belongs to another model");
    }
    if (token >= config_.vocab) {
        throw std::invalid_argument("aios::nn::QuantizedTransformer: token id out of range");
    }
    const std::size_t pos = cache.len_;
    if (pos >= cache.capacity_) {
        throw std::length_error("aios::nn::QuantizedTransformer: KV cache is full");
    }
    Tensor logits =
        detail::step_pass(std::span<Tensor>(cache.k_), std::span<Tensor>(cache.v_), pos, token, tok_emb_, pos_emb_,
                          std::span<const QuantizedLayer<M>>(layers_), final_gain_, w_out_, config_.n_heads);
    cache.len_ = pos + 1;
    return logits;
}

template <typename M>
std::vector<std::uint32_t> QuantizedTransformer<M>::generate_cached(std::span<const std::uint32_t> prompt,
                                                                    std::size_t n) const {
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

template <typename M>
std::size_t QuantizedTransformer<M>::weight_bytes() const noexcept {
    std::size_t n = 4 * (tok_emb_.numel() + pos_emb_.numel() + final_gain_.numel());
    for (const QuantizedLayer<M>& l : layers_) {
        n += 4 * (l.attn_gain.numel() + l.mlp_gain.numel());
        n += storage_bytes(l.wq) + storage_bytes(l.wk) + storage_bytes(l.wv) + storage_bytes(l.wo) +
             storage_bytes(l.w1) + storage_bytes(l.w2);
    }
    return n + storage_bytes(w_out_);
}

namespace {

bool finite(const Tensor& t) noexcept {
    return std::ranges::all_of(t.data(),
                               [](float v) { return (std::bit_cast<std::uint32_t>(v) & 0x7f800000U) != 0x7f800000U; });
}

template <typename M>
bool finite_scales(const M& m) noexcept {
    return std::ranges::all_of(m.scales, [](std::uint16_t h) { return (h & 0x7c00U) != 0x7c00U; });
}

}  // namespace

template <typename M>
bool QuantizedTransformer<M>::weights_finite() const noexcept {
    bool ok = finite(tok_emb_) && finite(pos_emb_) && finite(final_gain_) && finite_scales(w_out_);
    for (const QuantizedLayer<M>& l : layers_) {
        ok = ok && finite(l.attn_gain) && finite(l.mlp_gain) && finite_scales(l.wq) && finite_scales(l.wk) &&
             finite_scales(l.wv) && finite_scales(l.wo) && finite_scales(l.w1) && finite_scales(l.w2);
    }
    return ok;
}

template class QuantizedTransformer<Q8Matrix>;
template class QuantizedTransformer<Q4Matrix>;

}  // namespace aios::nn

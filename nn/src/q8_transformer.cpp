#include "aios/nn/q8_transformer.hpp"

#include <stdexcept>

#include "transformer_blocks.hpp"

namespace aios::nn {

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

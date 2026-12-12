#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "aios/nn/tensor.hpp"

/// A small decoder-only transformer on the scalar reference backend (roadmap M5.16b). Pre-norm blocks:
/// x += MultiHeadAttention(RMSNorm(x)); x += W2 SiLU(W1 RMSNorm(x)); logits = RMSNorm(x) W_out.
/// Learned token and position embeddings. Every op is from reference_ops/attention/math, so a forward
/// pass is bit-exact across compilers and across the SIMD backends that match the reference.
/// Weights come from a seed for now; loading trained weights is roadmap M5.18.
namespace aios::nn {

struct TransformerConfig {
    std::size_t vocab = 0;
    std::size_t d_model = 0;
    std::size_t n_heads = 0;  ///< must divide d_model
    std::size_t d_ff = 0;
    std::size_t n_layers = 0;
    std::size_t max_seq = 0;  ///< context length; position embeddings exist for [0, max_seq)
};

struct TransformerLayer {
    Tensor attn_gain{Shape{}};  ///< [d_model]
    Tensor wq{Shape{}};         ///< [d_model, d_model]
    Tensor wk{Shape{}};         ///< [d_model, d_model]
    Tensor wv{Shape{}};         ///< [d_model, d_model]
    Tensor wo{Shape{}};         ///< [d_model, d_model]
    Tensor mlp_gain{Shape{}};   ///< [d_model]
    Tensor w1{Shape{}};         ///< [d_model, d_ff]
    Tensor w2{Shape{}};         ///< [d_ff, d_model]
};

class TinyTransformer {
public:
    /// Throws std::invalid_argument when a size is zero or n_heads does not divide d_model.
    TinyTransformer(const TransformerConfig& config, std::uint64_t seed);

    /// Logits [tokens.size(), vocab]. Row i depends only on tokens[0..i] (causal). Throws
    /// std::invalid_argument on an empty sequence, a sequence longer than max_seq or a token >= vocab.
    [[nodiscard]] Tensor forward(std::span<const std::uint32_t> tokens) const;

    /// Greedy decoding: appends the arg-max token (lowest id on ties) n times or until max_seq tokens.
    /// The prompt must satisfy forward()'s rules (checked up front, even for n == 0).
    /// Recomputes the whole prefix each step; the KV cache (M5.17) must reproduce it bit for bit.
    [[nodiscard]] std::vector<std::uint32_t> generate(std::span<const std::uint32_t> prompt, std::size_t n) const;

    [[nodiscard]] const TransformerConfig& config() const noexcept { return config_; }

private:
    /// Throws std::invalid_argument unless 1 <= tokens.size() <= max_seq and every token < vocab.
    void check_tokens(std::span<const std::uint32_t> tokens) const;

    TransformerConfig config_;
    Tensor tok_emb_{Shape{}};  ///< [vocab, d_model]
    Tensor pos_emb_{Shape{}};  ///< [max_seq, d_model]
    std::vector<TransformerLayer> layers_;
    Tensor final_gain_{Shape{}};  ///< [d_model]
    Tensor w_out_{Shape{}};       ///< [d_model, vocab]
};

}  // namespace aios::nn

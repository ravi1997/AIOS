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

/// Keys and values of every layer for the tokens decoded so far (roadmap M5.17). All memory is allocated
/// up front from the model's max_seq, so decoding never allocates for the cache and never exceeds bytes().
class KvCache {
public:
    [[nodiscard]] std::size_t size() const noexcept { return len_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    void clear() noexcept { len_ = 0; }

private:
    friend class TinyTransformer;
    template <typename M>
    friend class QuantizedTransformer;
    KvCache(std::size_t layers, std::size_t capacity, std::size_t d_model, std::uint64_t owner);

    std::vector<Tensor> k_;  ///< per layer, [capacity, d_model]
    std::vector<Tensor> v_;  ///< per layer, [capacity, d_model]
    std::size_t len_{0};
    std::size_t capacity_{0};
    std::size_t bytes_{0};
    std::uint64_t owner_{0};  ///< weights_id_ of the model that made it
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

    /// An empty cache sized for this model's configuration.
    [[nodiscard]] KvCache make_cache() const;

    /// Decodes one token at position cache.size() and returns its logits [1, vocab], bit-identical to
    /// that row of forward() over the whole sequence. Throws std::length_error when the cache is full and
    /// std::invalid_argument for a token >= vocab or a cache shaped for another model; either way the
    /// cache is unchanged. A cache works only with the model that made it (or a copy of that model),
    /// since cached keys and values depend on the weights, not just the shapes.
    [[nodiscard]] Tensor step(KvCache& cache, std::uint32_t token) const;

    /// generate() with a KV cache: same tokens, linear instead of quadratic work per step.
    [[nodiscard]] std::vector<std::uint32_t> generate_cached(std::span<const std::uint32_t> prompt,
                                                             std::size_t n) const;

    [[nodiscard]] const TransformerConfig& config() const noexcept { return config_; }

    /// Every parameter tensor in the fixed file order (model_file.hpp): token and position embeddings,
    /// then per layer attn_gain, wq, wk, wv, wo, mlp_gain, w1, w2, then final_gain and w_out.
    [[nodiscard]] std::vector<const Tensor*> parameters() const;

private:
    /// Throws std::invalid_argument unless 1 <= tokens.size() <= max_seq and every token < vocab.
    void check_tokens(std::span<const std::uint32_t> tokens) const;

    friend class ModelFileAccess;
    friend class GgufModelAccess;
    friend class Trainer;
    [[nodiscard]] std::vector<Tensor*> mutable_parameters();

    TransformerConfig config_;
    /// Identifies these weights for KvCache binding: unique per constructed model, shared by copies.
    std::uint64_t weights_id_{0};
    Tensor tok_emb_{Shape{}};  ///< [vocab, d_model]
    Tensor pos_emb_{Shape{}};  ///< [max_seq, d_model]
    std::vector<TransformerLayer> layers_;
    Tensor final_gain_{Shape{}};  ///< [d_model]
    Tensor w_out_{Shape{}};       ///< [d_model, vocab]
};

}  // namespace aios::nn

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/q4.hpp"
#include "aios/nn/q8.hpp"
#include "aios/nn/tensor.hpp"
#include "aios/nn/transformer.hpp"

/// TinyTransformer with its weight matrices kept quantised (roadmap M5.19c Q8_0, M5.30b Q4_0): about a
/// quarter (Q8_0) or an eighth (Q4_0) of the memory. It runs the same blocks as TinyTransformer with
/// q8_matmul or q4_matmul in place of ref::matmul, so its logits are bit-identical to a TinyTransformer
/// holding the dequantised weights, e.g. the same GGUF file read by load_gguf_transformer. Embeddings
/// and norm gains stay F32.
namespace aios::nn {

namespace detail {
struct QuantizedLoader;
}  // namespace detail

/// One block's weights; matrices one output per row ([out, in]) as ggml stores them.
template <typename M>
struct QuantizedLayer {
    Tensor attn_gain{Shape{}};
    M wq;
    M wk;
    M wv;
    M wo;
    Tensor mlp_gain{Shape{}};
    M w1;
    M w2;
};

/// M is Q8Matrix or Q4Matrix (explicitly instantiated in q8_transformer.cpp).
template <typename M>
class QuantizedTransformer {
public:
    /// Same contract as TinyTransformer::forward: logits [tokens.size(), vocab], causal; throws
    /// std::invalid_argument on an empty sequence, one longer than max_seq or a token >= vocab.
    [[nodiscard]] Tensor forward(std::span<const std::uint32_t> tokens) const;
    /// Same contract as TinyTransformer::generate (greedy, lowest id on ties).
    [[nodiscard]] std::vector<std::uint32_t> generate(std::span<const std::uint32_t> prompt, std::size_t n) const;

    /// KV-cached decoding (roadmap M5.25a), same contracts as TinyTransformer's: an empty cache sized for
    /// this model; step() returns logits [1, vocab] bit-identical to that row of forward(); a cache works
    /// only with the model that made it or a copy of it (std::invalid_argument otherwise), throws
    /// std::length_error when full, and generate_cached() returns exactly what generate() returns.
    [[nodiscard]] KvCache make_cache() const;
    [[nodiscard]] Tensor step(KvCache& cache, std::uint32_t token) const;
    [[nodiscard]] std::vector<std::uint32_t> generate_cached(std::span<const std::uint32_t> prompt,
                                                             std::size_t n) const;

    [[nodiscard]] const TransformerConfig& config() const noexcept { return config_; }
    /// The weights, read-only (M5.78: aios-nn-export-intent bakes them into a freestanding header).
    [[nodiscard]] const Tensor& tok_emb() const noexcept { return tok_emb_; }
    [[nodiscard]] const Tensor& pos_emb() const noexcept { return pos_emb_; }
    [[nodiscard]] std::span<const QuantizedLayer<M>> layers() const noexcept { return layers_; }
    [[nodiscard]] const Tensor& final_gain() const noexcept { return final_gain_; }
    [[nodiscard]] const M& w_out() const noexcept { return w_out_; }
    /// True when every F32 weight (embeddings, gains) is finite and every block scale is a finite F16
    /// (M5.78 review): the loader accepts any bits, so a tool that bakes the weights checks first.
    [[nodiscard]] bool weights_finite() const noexcept;
    /// Bytes of weight storage: F32 tensors at 4 per element; per 32 matrix weights, 34 bytes for Q8_0
    /// and 18 for Q4_0 (an F16 scale and the codes).
    [[nodiscard]] std::size_t weight_bytes() const noexcept;

private:
    friend struct detail::QuantizedLoader;
    QuantizedTransformer();  // draws a fresh weights id
    void check_tokens(std::span<const std::uint32_t> tokens) const;

    TransformerConfig config_;
    std::uint64_t weights_id_{0};  ///< binds KV caches to these weights; shared by copies
    Tensor tok_emb_{Shape{}};
    Tensor pos_emb_{Shape{}};
    std::vector<QuantizedLayer<M>> layers_;
    Tensor final_gain_{Shape{}};
    M w_out_;
};

using Q8TransformerLayer = QuantizedLayer<Q8Matrix>;
using Q8Transformer = QuantizedTransformer<Q8Matrix>;
using Q4Transformer = QuantizedTransformer<Q4Matrix>;
extern template class QuantizedTransformer<Q8Matrix>;
extern template class QuantizedTransformer<Q4Matrix>;

/// Loads a GGUF TinyTransformer (gguf_transformer.hpp) whose weight matrices are Q8_0, keeping them
/// quantised; the same checks as load_gguf_transformer, and WrongTensorType for any other matrix type.
[[nodiscard]] std::expected<Q8Transformer, GgufModelError> load_gguf_q8_transformer(
    std::span<const std::uint8_t> bytes);
/// The same for Q4_0 matrices (roadmap M5.30b).
[[nodiscard]] std::expected<Q4Transformer, GgufModelError> load_gguf_q4_transformer(
    std::span<const std::uint8_t> bytes);

}  // namespace aios::nn

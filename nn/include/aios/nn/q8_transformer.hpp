#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/q8.hpp"
#include "aios/nn/tensor.hpp"
#include "aios/nn/transformer.hpp"

/// TinyTransformer with its weight matrices kept in Q8_0 (roadmap M5.19c): about a quarter of the
/// memory. It runs the same blocks as TinyTransformer with q8_matmul in place of ref::matmul, so its
/// logits are bit-identical to a TinyTransformer holding the dequantised weights, e.g. the same GGUF
/// file read by load_gguf_transformer. Embeddings and norm gains stay F32.
namespace aios::nn {

/// One block's weights; matrices one output per row ([out, in]) as ggml stores them.
struct Q8TransformerLayer {
    Tensor attn_gain{Shape{}};
    Q8Matrix wq;
    Q8Matrix wk;
    Q8Matrix wv;
    Q8Matrix wo;
    Tensor mlp_gain{Shape{}};
    Q8Matrix w1;
    Q8Matrix w2;
};

class Q8Transformer {
public:
    /// Same contract as TinyTransformer::forward: logits [tokens.size(), vocab], causal; throws
    /// std::invalid_argument on an empty sequence, one longer than max_seq or a token >= vocab.
    [[nodiscard]] Tensor forward(std::span<const std::uint32_t> tokens) const;
    /// Same contract as TinyTransformer::generate (greedy, lowest id on ties).
    [[nodiscard]] std::vector<std::uint32_t> generate(std::span<const std::uint32_t> prompt, std::size_t n) const;

    [[nodiscard]] const TransformerConfig& config() const noexcept { return config_; }
    /// Bytes of weight storage: F32 tensors at 4 per element, Q8_0 matrices at 34 per 32 elements.
    [[nodiscard]] std::size_t weight_bytes() const noexcept;

private:
    friend std::expected<Q8Transformer, GgufModelError> load_gguf_q8_transformer(std::span<const std::uint8_t> bytes);
    Q8Transformer() = default;
    void check_tokens(std::span<const std::uint32_t> tokens) const;

    TransformerConfig config_;
    Tensor tok_emb_{Shape{}};
    Tensor pos_emb_{Shape{}};
    std::vector<Q8TransformerLayer> layers_;
    Tensor final_gain_{Shape{}};
    Q8Matrix w_out_;
};

/// Loads a GGUF TinyTransformer (gguf_transformer.hpp) whose weight matrices are Q8_0, keeping them
/// quantised; the same checks as load_gguf_transformer, and WrongTensorType for any other matrix type.
[[nodiscard]] std::expected<Q8Transformer, GgufModelError> load_gguf_q8_transformer(
    std::span<const std::uint8_t> bytes);

}  // namespace aios::nn

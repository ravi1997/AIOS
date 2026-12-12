#pragma once

#include <cstdint>
#include <expected>

#include "aios/core/sha256.hpp"
#include "aios/nn/tensor.hpp"
#include "aios/nn/tokenizer.hpp"
#include "aios/services/vector_index.hpp"

namespace aios::services {

enum class EmbedderError : std::uint8_t {
    NotAMatrix,     ///< The table is not a non-empty [rows, dim] tensor.
    TableTooSmall,  ///< Fewer rows than the tokenizer has ids.
};

/// An Embedder backed by the native engine (roadmap M2.15a): the text's BPE tokens, each looked up
/// in a learned [vocab, dim] table (for example a model's token embeddings), averaged.
///
/// Bit-exact: rows are summed in token order with plain float adds (the build forbids FMA
/// contraction and fast-math) and divided once by the count, so every backend that replays the
/// same tokens gets the same vector. The model hash covers the tokenizer's merges and every
/// weight's bit pattern, so an index knows exactly which model built it.
/// TODO(roadmap M5.7): take the table from the model manager by hash instead of by value.
class TokenTableEmbedder final : public Embedder {
public:
    [[nodiscard]] static std::expected<TokenTableEmbedder, EmbedderError> create(nn::BpeTokenizer tokenizer,
                                                                                 nn::Tensor table);

    [[nodiscard]] std::size_t dim() const noexcept override { return table_.shape()[1]; }
    [[nodiscard]] Embedding embed(std::string_view text) const override;
    [[nodiscard]] core::Digest model_hash() const override { return hash_; }

private:
    TokenTableEmbedder(nn::BpeTokenizer tokenizer, nn::Tensor table);

    nn::BpeTokenizer tokenizer_;
    nn::Tensor table_;
    core::Digest hash_{};
};

}  // namespace aios::services

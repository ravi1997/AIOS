#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string_view>
#include <vector>

#include "aios/nn/transformer.hpp"

/// TinyTransformer in GGUF form (roadmap M5.11c), so models move between AIOS and ggml tooling.
/// general.architecture is kGgufTinyArchitecture; the configuration is stored as u64 values under
/// "<arch>.vocab_size", ".embedding_length", ".head_count", ".feed_forward_length", ".block_count" and
/// ".context_length". Tensors use the llama.cpp names (token_embd, position_embd, blk.N.attn_norm,
/// attn_q, attn_k, attn_v, attn_output, ffn_norm, ffn_up, ffn_down, output_norm, output; each ".weight")
/// and ggml layout: dims fastest-first and matrices stored one output per row, so a weight that
/// TinyTransformer keeps as [in, out] is written transposed with dims {in, out}. Embeddings keep their
/// rows. The loader takes any type parse_gguf decodes (F32, F16, Q8_0, Q4_0), all exact in F32, so a
/// loaded model computes bit for bit like the native file with the same weights.
namespace aios::nn {

inline constexpr std::string_view kGgufTinyArchitecture = "aios-tiny";

enum class GgufModelError : std::uint8_t {
    Malformed,          ///< parse_gguf or read_f32_tensor refused the file
    WrongArchitecture,  ///< general.architecture is missing or not kGgufTinyArchitecture
    BadConfig,          ///< a configuration key is missing, not an unsigned integer, or invalid
    MissingTensor,      ///< a tensor the configuration needs is absent
    UnexpectedTensor,   ///< the file holds tensors the model does not use
    ShapeMismatch,      ///< a tensor's dims differ from what the configuration implies
    WrongTensorType,    ///< load_gguf_q8/q4_transformer: a weight matrix is not stored as Q8_0/Q4_0
};

/// How save_gguf stores the weight matrices (attention, MLP and output projections). Embeddings and
/// norm gains always stay F32.
enum class GgufWeights : std::uint8_t {
    F32,
    Q8_0,  ///< quantize_q8_0 (q8.hpp); every matrix's input width must be a multiple of kQ8Block
    Q4_0,  ///< quantize_q4_0 (q4.hpp); every matrix's input width must be a multiple of kQ4Block
};

/// GGUF v3 with 32-byte alignment. Deterministic: the same model always gives the same bytes.
/// Throws std::invalid_argument when Q8_0 or Q4_0 is asked for and an input width is not whole blocks.
[[nodiscard]] std::vector<std::uint8_t> save_gguf(const TinyTransformer& model, GgufWeights weights = GgufWeights::F32);

/// Every shape is checked against the configuration before the model is allocated, so a header can
/// only claim as many weights as the buffer holds.
[[nodiscard]] std::expected<TinyTransformer, GgufModelError> load_gguf_transformer(std::span<const std::uint8_t> bytes);

}  // namespace aios::nn

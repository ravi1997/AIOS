#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "aios/nn/transformer.hpp"

/// Native model file format, version 1 (roadmap M5.18). All integers little-endian:
///   magic "AIOSMDL\0" | u32 version = 1 | u32 kind = 1 (TinyTransformer)
///   u64 vocab, d_model, n_heads, d_ff, n_layers, max_seq
///   u32 tensor count, then per tensor in TinyTransformer::parameters() order:
///     u32 rank | rank x u64 dims | numel x u32 IEEE-754 bit patterns, row-major
///   u64 FNV-1a of every preceding byte (the file hash; it identifies the model).
/// Floats travel as bit patterns, so a load reproduces every weight, NaN payloads and -0 included.
namespace aios::nn {

enum class ModelFileError : std::uint8_t {
    Truncated,           ///< the file ends inside a field
    BadMagic,            ///< not an AIOS model file
    UnsupportedVersion,  ///< a version or kind this loader does not know
    BadConfig,           ///< the configuration is not a valid TinyTransformer
    ShapeMismatch,       ///< a tensor's count, rank or dims differ from what the configuration implies
    TrailingBytes,       ///< bytes after the hash
    HashMismatch,        ///< the content does not match its hash
};

[[nodiscard]] std::vector<std::uint8_t> save_model(const TinyTransformer& model);
[[nodiscard]] std::expected<TinyTransformer, ModelFileError> load_model(std::span<const std::uint8_t> bytes);

/// FNV-1a 64 over bytes: the value stored in a file's last 8 bytes, computed over the bytes before them.
[[nodiscard]] std::uint64_t fnv1a64(std::span<const std::uint8_t> bytes) noexcept;
/// The hash a valid file carries (its last 8 bytes); 0 for a file shorter than 8 bytes.
[[nodiscard]] std::uint64_t model_file_hash(std::span<const std::uint8_t> file) noexcept;

}  // namespace aios::nn

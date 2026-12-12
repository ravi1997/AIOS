#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "aios/nn/tensor.hpp"

/// Read-only GGUF v3 importer (roadmap M5.11a). Imported weights are data, never foundational:
/// nothing in the engine depends on them, and every field is bounds-checked against the buffer
/// before it is used, so a hostile file can only be refused. Little-endian hosts only.
/// Layout: u32 magic "GGUF" | u32 version (3) | u64 tensor count | u64 metadata count |
///   metadata: string key, u32 value type, value | tensor infos: string name, u32 n_dims,
///   n_dims x u64 dims (fastest-varying first), u32 ggml type, u64 offset into the data section |
///   padding to general.alignment (default 32) | data section.
/// Strings are u64 length + bytes, without terminator.
namespace aios::nn {

enum class GgufError : std::uint8_t {
    Truncated,              ///< a field runs past the end of the buffer
    BadMagic,               ///< not a GGUF file
    UnsupportedVersion,     ///< only version 3 is read
    BadValueType,           ///< a metadata value type this reader does not know, or a nested array
    DuplicateKey,           ///< the same metadata key twice
    TooLarge,               ///< a count or size above this reader's limits
    BadAlignment,           ///< general.alignment is zero, not a power of two, or not a u32
    TensorOutOfRange,       ///< a tensor's bytes do not lie inside the data section
    DuplicateTensor,        ///< the same tensor name twice
    NoSuchTensor,           ///< read_f32_tensor: no tensor by that name
    UnsupportedTensorType,  ///< read_f32_tensor: the tensor is not F32
    UnsupportedRank,        ///< read_f32_tensor: only rank 1 and 2 map onto Tensor
};

/// The ggml element types this reader can size; others are refused at parse time.
enum class GgmlType : std::uint32_t { F32 = 0, F16 = 1 };

/// Scalars widen: unsigned to u64, signed to i64, floats to double.
using GgufScalar = std::variant<std::uint64_t, std::int64_t, double, bool, std::string>;
using GgufArray = std::vector<GgufScalar>;
using GgufValue = std::variant<std::uint64_t, std::int64_t, double, bool, std::string, GgufArray>;

struct GgufTensorInfo {
    std::string name;
    std::vector<std::uint64_t> dims;  ///< as stored: fastest-varying first
    GgmlType type{GgmlType::F32};
    std::uint64_t offset{0};  ///< from the start of the data section
    std::uint64_t bytes{0};   ///< size of its data
};

struct GgufFile {
    std::uint32_t version{0};
    std::vector<std::pair<std::string, GgufValue>> metadata;  ///< in file order
    std::vector<GgufTensorInfo> tensors;                      ///< in file order
    std::uint64_t data_offset{0};                             ///< start of the data section in the buffer

    [[nodiscard]] const GgufValue* find(std::string_view key) const noexcept;
    [[nodiscard]] const GgufTensorInfo* tensor(std::string_view name) const noexcept;
};

/// Limits that bound memory whatever the header claims.
inline constexpr std::uint64_t kGgufMaxEntries = 1U << 20;  ///< metadata entries, tensors, array elements
inline constexpr std::uint64_t kGgufMaxDims = 4;

[[nodiscard]] std::expected<GgufFile, GgufError> parse_gguf(std::span<const std::uint8_t> bytes);

/// Copies an F32 tensor out of `bytes` (the same buffer `file` was parsed from) as a row-major
/// Tensor: GGUF dims {n} become {n}, dims {cols, rows} become {rows, cols}.
[[nodiscard]] std::expected<Tensor, GgufError> read_f32_tensor(const GgufFile& file,
                                                               std::span<const std::uint8_t> bytes,
                                                               std::string_view name);

}  // namespace aios::nn

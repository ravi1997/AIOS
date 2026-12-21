#pragma once

// The command-completion protocol (roadmap M5.45): a client calls the completer domain with
// kCompleteTag and a Request; the reply carries a Reply under the same tag. kStopTag ends the
// server. Both structs fit one 112-byte IPC message payload. Freestanding: no std, no heap.

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/transformer.hpp"

namespace aios::nn::fs::completion {

inline constexpr std::uint64_t kCompleteTag = 0xC0'3E'0001;
inline constexpr std::uint64_t kStopTag = 0xC0'3E'0002;

inline constexpr std::uint32_t kOk = 0;
inline constexpr std::uint32_t kRefused = 1;     ///< outside the alphabet, a '\n', or too long for the window
inline constexpr std::uint32_t kBadRequest = 2;  ///< malformed: wrong tag or size, or a length past the buffer

inline constexpr std::uint32_t kMaxText = 32;

// NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
struct Request {
    std::uint32_t length = 0;
    char prefix[kMaxText] = {};
};

struct Reply {
    std::uint32_t status = kBadRequest;
    std::uint32_t length = 0;
    std::uint32_t confidence_bits = 0;  ///< the float confidence, bit for bit
    char rest[kMaxText] = {};
};
// NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)

/// Completes `req` with `m` (greedy, as fs::complete). kv holds kv_floats(m) floats and work
/// complete_floats(m). Never reads past req.prefix, whatever req.length says.
[[nodiscard]] inline Reply answer(const TransformerRef& m, const char* alphabet, std::size_t alphabet_len,
                                  const Request& req, float* kv, float* work) noexcept {
    Reply r;
    if (req.length > kMaxText) {
        return r;
    }
    float confidence = 0.0F;
    const long n = complete(m, alphabet, alphabet_len, static_cast<const char*>(req.prefix), req.length, kv, work,
                            static_cast<char*>(r.rest), kMaxText, &confidence);
    if (n < 0) {
        r.status = kRefused;
        return r;
    }
    r.status = kOk;
    r.length = static_cast<std::uint32_t>(n);
    r.confidence_bits = __builtin_bit_cast(std::uint32_t, confidence);
    return r;
}

}  // namespace aios::nn::fs::completion

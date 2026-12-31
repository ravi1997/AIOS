#pragma once

// The command-completion protocol (roadmap M5.45): a client calls the completer domain with
// kCompleteTag and a Request; the reply carries a Reply under the same tag. kInfoTag (any payload)
// answers an Info naming the model (M5.50); kTopTag answers the 3 best completions (M5.52b). kStopTag ends the server.
// Every struct fits one 112-byte IPC message payload. Freestanding: no std, no heap.

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/gguf_hash.hpp"
#include "aios/nn/freestanding/q8_transformer.hpp"
#include "aios/nn/freestanding/service_stats.hpp"
#include "aios/nn/freestanding/transformer.hpp"

namespace aios::nn::fs::completion {

inline constexpr std::uint64_t kCompleteTag = 0xC0'3E'0001;
inline constexpr std::uint64_t kStopTag = 0xC0'3E'0002;
inline constexpr std::uint64_t kInfoTag = 0xC0'3E'0003;
inline constexpr std::uint64_t kTopTag = 0xC0'3E'0004;    ///< a TopRequest; the reply is a TopReply (M5.52b, M5.58)
inline constexpr std::uint64_t kStatsTag = 0xC0'3E'0005;  ///< any payload; the reply is a ServiceStats (M5.56)

/// M5.62: the tags this service answers. Any other tag gets a default Reply (kBadRequest) under its own
/// tag and counts as malformed, instead of being parsed as a completion request.
constexpr bool known_tag(std::uint64_t tag) {
    return tag == kCompleteTag || tag == kStopTag || tag == kInfoTag || tag == kTopTag || tag == kStatsTag;
}

/// completer_eval_set_hash() and the completer floor (nn/src/eval.cpp): the held-out set a client can
/// check the baked model passed. A test pins both to the hosted values.
inline constexpr std::uint64_t kCompleterEvalSetHash = 0xd0c632d752bae445ULL;
inline constexpr std::uint32_t kCompleterEvalFloor = 20;

inline constexpr std::uint32_t kOk = kServiceOk;
inline constexpr std::uint32_t kRefused =
    kServiceRefused;  ///< outside the alphabet, a '\n', or too long for the window
inline constexpr std::uint32_t kBadRequest =
    kServiceBadRequest;  ///< malformed: wrong tag or size, or a length past the buffer

inline constexpr std::uint32_t kMaxText = 32;

/// Bytes of the kernel completer service's user stack (four pages, M6.17) its KV cache and complete()
/// buffers may take, leaving the rest for calls. kernel/user/complete.cpp asserts it for the baked
/// model, and aios-nn-export-intent completer-q8 <file> refuses a model that needs more (M5.78 review).
inline constexpr std::size_t kServiceBufferBytes = 12 * 1024;

/// True when `m`'s kv_floats + complete_floats fit in `budget` bytes.
template <typename Model>
[[nodiscard]] constexpr bool fits_service_stack(const Model& m, std::size_t budget = kServiceBufferBytes) noexcept {
    return (kv_floats(m) + complete_floats(m)) * sizeof(float) <= budget;
}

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
    std::uint32_t steps = 0;  ///< model steps this request took, refused ones included (M5.63)
};

/// Alternatives in a TopReply, and the room each has: three fit one message.
inline constexpr std::uint32_t kTop = 3;
inline constexpr std::uint32_t kTopText = 24;

/// The windows the kernel completer service and its client take (M5.87): every alternative of a model
/// with max_seq <= kMaxServiceWindow fits kTopText, and the client completes a kClientPrefix-character
/// prefix, so the window needs kClientPrefix + 2 positions (the '\n' frame and one to complete).
inline constexpr std::size_t kMaxServiceWindow = kTopText + 1;
inline constexpr std::size_t kClientPrefix = 12;
[[nodiscard]] constexpr bool service_window_ok(std::size_t max_seq) noexcept {
    return max_seq >= kClientPrefix + 2 && max_seq <= kMaxServiceWindow;
}

struct Alternative {
    std::uint32_t length = 0;
    std::uint32_t confidence_bits = 0;
    char rest[kTopText] = {};
};

/// fs::complete_k with the request's k: best first character first; alternatives[0] is the Reply's
/// answer, and alternatives[count..kTop) are empty.
struct TopReply {
    std::uint32_t status = kBadRequest;
    std::uint32_t count = 0;
    std::uint32_t steps = 0;  ///< model steps all alternatives took together (M5.63)
    Alternative alternatives[kTop] = {};
};

/// A top-k request (M5.58): the k best completions, 1 <= k <= kTop; any other k is malformed.
struct TopRequest {
    std::uint32_t k = kTop;
    Request request;
};
// NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)

/// What answers: the model file hash (fs::model_file_hash of the native file, or the fnv1a64 of the
/// GGUF Q8_0 file a Q8_0 model was baked from, M5.46c3), the held-out set and floor it is scored
/// against, and the longest prefix it accepts.
/// Info::weights: the weight format the server runs, named by its GGUF tensor type id (M5.76).
inline constexpr std::uint32_t kWeightsF32 = 0;
inline constexpr std::uint32_t kWeightsQ8_0 = 8;

struct Info {
    std::uint64_t model_hash = 0;
    std::uint64_t eval_set_hash = 0;
    std::uint32_t eval_floor = 0;
    std::uint32_t max_prefix = 0;
    std::uint32_t weights = kWeightsF32;  ///< kWeightsF32 or kWeightsQ8_0 (M5.76)
    std::uint32_t reserved = 0;           ///< always 0
};

[[nodiscard]] inline Info info(const TransformerRef& m) noexcept {
    return Info{.model_hash = model_file_hash(m),
                .eval_set_hash = kCompleterEvalSetHash,
                .eval_floor = kCompleterEvalFloor,
                .max_prefix = static_cast<std::uint32_t>(m.max_seq < 2 ? 0 : m.max_seq - 2),
                .weights = kWeightsF32};
}

/// The same for a Q8_0 model, named by the hash of the GGUF Q8_0 file it is (gguf_q8_file_hash,
/// recomputed from the weights, M5.46d), so altered weights name a different file.
[[nodiscard]] inline Info info(const Q8TransformerRef& m) noexcept {
    return Info{.model_hash = gguf_q8_file_hash(m),
                .eval_set_hash = kCompleterEvalSetHash,
                .eval_floor = kCompleterEvalFloor,
                .max_prefix = static_cast<std::uint32_t>(m.max_seq < 2 ? 0 : m.max_seq - 2),
                .weights = kWeightsQ8_0};
}

/// The most model steps k completions can take on the server `info` names (M5.69): each runs at
/// most one whole window of max_prefix + 2 positions. 64-bit, so no peer value can wrap it.
[[nodiscard]] constexpr std::uint64_t max_steps(const Info& info, std::uint32_t k) noexcept {
    return std::uint64_t{k} * (std::uint64_t{info.max_prefix} + 2);
}

/// Whether a top-k reply's `top` steps saved work against one completion's `one` steps (M5.69):
/// both counts nonzero and within max_steps, k in 1..kTop, and top < k * one in 64 bits, so a
/// fabricated count cannot wrap the comparison.
[[nodiscard]] constexpr bool top_saves(const Info& info, std::uint32_t one, std::uint32_t top,
                                       std::uint32_t k) noexcept {
    return k >= 1 && k <= kTop && one != 0 && top != 0 && one <= max_steps(info, 1) && top <= max_steps(info, k) &&
           std::uint64_t{top} < std::uint64_t{k} * one;
}

/// Completes `req` with `m` (greedy, as fs::complete). kv holds kv_floats(m) floats and work
/// complete_floats(m). Never reads past req.prefix, whatever req.length says. Model is a
/// TransformerRef or a Q8TransformerRef (M5.46c3).
template <typename Model>
[[nodiscard]] inline Reply answer(const Model& m, const char* alphabet, std::size_t alphabet_len, const Request& req,
                                  float* kv, float* work) noexcept {
    Reply r;
    if (req.length > kMaxText) {
        return r;
    }
    float confidence = 0.0F;
    std::size_t steps = 0;
    const long n = complete(m, alphabet, alphabet_len, static_cast<const char*>(req.prefix), req.length, kv, work,
                            static_cast<char*>(r.rest), kMaxText, &confidence, &steps);
    r.steps = static_cast<std::uint32_t>(steps);  // at most max_seq
    if (n < 0) {
        r.status = kRefused;
        return r;
    }
    r.status = kOk;
    r.length = static_cast<std::uint32_t>(n);
    r.confidence_bits = __builtin_bit_cast(std::uint32_t, confidence);
    return r;
}

/// Whether a client may read a reply that came over IPC: an answer (kOk) whose length fits its
/// buffer. Message::as checks only the tag and the size, so a peer controls every field.
[[nodiscard]] constexpr bool valid(const Reply& r) noexcept {
    return r.status == kOk && r.length <= kMaxText;
}

/// As above for a TopReply: at most kTop alternatives, each no longer than kTopText. Lengths past
/// count are never read.
[[nodiscard]] constexpr bool valid(const TopReply& r) noexcept {
    if (r.status != kOk || r.count > kTop) {
        return false;
    }
    for (std::uint32_t i = 0; i < r.count; ++i) {
        if (r.alternatives[i].length > kTopText) {  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
            return false;
        }
    }
    return true;
}

/// The top.k best completions of top.request (fs::complete_k), in alternatives[0..k); the rest stay
/// empty. kBadRequest when k is outside 1..kTop or the length is past the buffer; kRefused also when
/// an alternative is longer than kTopText, which a model with max_seq <= kTopText + 1 never produces.
template <typename Model>
[[nodiscard]] inline TopReply answer_top(const Model& m, const char* alphabet, std::size_t alphabet_len,
                                         const TopRequest& top, float* kv, float* work) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-constant-array-index,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    TopReply r;
    const Request& req = top.request;
    if (top.k == 0 || top.k > kTop || req.length > kMaxText) {
        return r;
    }
    char text[kTop * kTopText];
    long lengths[kTop];
    float confidences[kTop];
    std::size_t steps = 0;
    const long n = complete_k(m, alphabet, alphabet_len, static_cast<const char*>(req.prefix), req.length, kv, work,
                              top.k, static_cast<char*>(text), kTopText, static_cast<long*>(lengths),
                              static_cast<float*>(confidences), &steps);
    r.steps = static_cast<std::uint32_t>(steps);  // at most kTop * max_seq
    if (n < 0) {
        r.status = kRefused;
        return r;
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
        Alternative& a = r.alternatives[i];
        a.length = static_cast<std::uint32_t>(lengths[i]);
        a.confidence_bits = __builtin_bit_cast(std::uint32_t, confidences[i]);
        for (std::size_t c = 0; c < a.length; ++c) {
            a.rest[c] = text[(i * kTopText) + c];
        }
    }
    r.status = kOk;
    r.count = static_cast<std::uint32_t>(n);
    return r;
    // NOLINTEND(cppcoreguidelines-pro-bounds-constant-array-index,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
}

}  // namespace aios::nn::fs::completion

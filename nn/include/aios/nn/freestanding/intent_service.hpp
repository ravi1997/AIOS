#pragma once

// The intent-reading protocol (roadmap M5.51): a client calls the intent domain with kReadTag and a
// Request holding one line; the reply, under the same tag, is a Reply with the IntentKind index
// (IntentClassifier) and the slots (SlotTagger::extract) as offsets into the line. kStopTag ends
// the server. kInfoTag (any payload) answers an Info naming both models and their eval sets (M5.55) and the slot
// confidence rule (M5.66). Every struct fits one 112-byte IPC message payload. Freestanding: no std, no heap.

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/intent.hpp"
#include "aios/nn/freestanding/service_stats.hpp"
#include "aios/nn/freestanding/slots.hpp"

namespace aios::nn::fs::intent_service {

inline constexpr std::uint64_t kReadTag = 0x1A7E'0001;
inline constexpr std::uint64_t kStopTag = 0x1A7E'0002;
inline constexpr std::uint64_t kInfoTag = 0x1A7E'0003;
inline constexpr std::uint64_t kStatsTag = 0x1A7E'0004;  ///< any payload; the reply is a ServiceStats (M5.56)

/// M5.62: the tags this service answers. Any other tag gets a default Reply (kBadRequest) under its own
/// tag and counts as malformed, instead of being parsed as a read request.
constexpr bool known_tag(std::uint64_t tag) {
    return tag == kReadTag || tag == kStopTag || tag == kInfoTag || tag == kStatsTag;
}

/// intent_eval_set_hash() and slot_eval_set_hash() (nn/src/eval.cpp), with the floors kIntentEvalFloor and
/// kSlotEvalFloor: the held-out sets a client can check the models were scored against. A test pins
/// them to the hosted values, so a change to either set or floor must update them here.
inline constexpr std::uint64_t kIntentEvalSetHash = 0x47e67319f7dac906ULL;
inline constexpr std::uint64_t kSlotEvalSetHash = 0xcda0be2e6002c19cULL;
inline constexpr std::uint32_t kIntentEvalFloor = 32;
inline constexpr std::uint32_t kSlotEvalFloor = 62;

inline constexpr std::uint32_t kOk = kServiceOk;
inline constexpr std::uint32_t kRefused = kServiceRefused;  ///< more than kMaxTokens tokens
inline constexpr std::uint32_t kBadRequest =
    kServiceBadRequest;  ///< malformed: wrong tag or size, or a length past the buffer

inline constexpr std::uint32_t kMaxText = 96;
inline constexpr std::size_t kMaxTokens = 16;

// NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
struct Request {
    std::uint32_t length = 0;
    char text[kMaxText] = {};
};
// NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)

/// Spans are byte offsets into the request's text; a length of 0 means the slot is absent.
struct Reply {
    std::uint32_t status = kBadRequest;
    std::uint32_t kind = 0;  ///< IntentKind index, Find = 0 ... Cancel = 4
    std::uint32_t object_begin = 0;
    std::uint32_t object_len = 0;
    std::uint32_t destination_begin = 0;
    std::uint32_t destination_len = 0;
    std::uint32_t has_goal = 0;
    std::uint32_t confidence_bits = 0;  ///< the classifier's confidence in kind, bit for bit (M5.54)
    std::uint64_t goal = 0;
    /// The slot tagger's confidence in each slot, bit for bit IntentSlots' (M5.61); 0 when absent.
    std::uint32_t object_confidence_bits = 0;
    std::uint32_t destination_confidence_bits = 0;
    std::uint32_t goal_confidence_bits = 0;
    std::uint32_t reserved = 0;  ///< always 0, so no stack bytes ride in the padding
};

/// What answers: each model's parameter hash (fs::param_hash) and the held-out set and floor it is
/// scored against.
struct Info {
    std::uint64_t classifier_hash = 0;
    std::uint64_t slot_tagger_hash = 0;
    std::uint64_t intent_eval_set_hash = 0;
    std::uint64_t slot_eval_set_hash = 0;
    std::uint32_t intent_eval_floor = 0;
    std::uint32_t slot_eval_floor = 0;
    /// How Reply's slot confidences are computed (M5.66): kSlotConfidenceRule, or 0 for none.
    std::uint32_t slot_confidence_rule = 0;
    std::uint32_t reserved = 0;  ///< always 0, so no stack bytes ride in the padding
};

/// Version of the slot confidence rule (M5.66). 1: a found slot's confidence is the minimum of the
/// slot tagger's probability over the span's tokens (M5.61). Bump it whenever that rule changes.
inline constexpr std::uint32_t kSlotConfidenceRule = 1;

/// Hashes the baked weights, so a server whose weights were altered names what it really runs.
[[nodiscard]] inline Info info() noexcept {
    const IntentModel intent = intent_model();
    const SlotModel slots = slot_model();
    return Info{.classifier_hash = param_hash(static_cast<const DenseRef*>(intent.layers), IntentModel::kLayers),
                .slot_tagger_hash = param_hash(static_cast<const DenseRef*>(slots.layers), SlotModel::kLayers),
                .intent_eval_set_hash = kIntentEvalSetHash,
                .slot_eval_set_hash = kSlotEvalSetHash,
                .intent_eval_floor = kIntentEvalFloor,
                .slot_eval_floor = kSlotEvalFloor,
                .slot_confidence_rule = kSlotConfidenceRule};
}

/// Whether [begin, begin + len) lies inside a text of `size` bytes, checked without overflow:
/// begin first, then len against what is left.
[[nodiscard]] constexpr bool span_ok(std::uint32_t begin, std::uint32_t len, std::uint32_t size) noexcept {
    return begin <= size && len <= size - begin;
}

/// Whether a slot's confidence bits fit the slot (M5.64): a probability in (0, 1] when the slot was
/// found, +0 exactly when it was not. NaN and infinities fail both.
[[nodiscard]] constexpr bool slot_confidence_ok(bool found, std::uint32_t bits) noexcept {
    if (!found) {
        return bits == 0;
    }
    const float p = __builtin_bit_cast(float, bits);
    return p > 0.0F && p <= 1.0F;
}

/// Whether a client may use a reply to a request of `size` bytes that came over IPC: an answer
/// (kOk) with a known kind, both spans inside the request and each slot confidence fitting its slot
/// (M5.64), has_goal 0 or 1 and a goal only with has_goal (M5.68). Message::as checks only the tag and the size, so a
/// peer controls every field.
[[nodiscard]] constexpr bool valid(const Reply& r, std::uint32_t size) noexcept {
    return r.status == kOk && r.kind < kIntentKinds && r.has_goal <= 1 && (r.has_goal == 1 || r.goal == 0) &&
           span_ok(r.object_begin, r.object_len, size) && span_ok(r.destination_begin, r.destination_len, size) &&
           slot_confidence_ok(r.object_len != 0, r.object_confidence_bits) &&
           slot_confidence_ok(r.destination_len != 0, r.destination_confidence_bits) &&
           slot_confidence_ok(r.has_goal != 0, r.goal_confidence_bits);
}

/// Reads `req` with the baked classifier and slot tagger. Never reads past req.text, whatever
/// req.length says. About 2 KiB of stack.
[[nodiscard]] inline Reply answer(const Request& req) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
    Reply r;
    if (req.length > kMaxText) {
        return r;
    }
    const char* text = static_cast<const char*>(req.text);
    TextSpan tokens[kMaxTokens];
    std::uint8_t tags[kMaxTokens];
    float slot_confidences[kMaxTokens];
    SlotSpans found;
    if (!extract_slots(text, req.length, tokens, tags, kMaxTokens, found, slot_confidences)) {
        r.status = kRefused;
        return r;
    }
    r.status = kOk;
    float confidence = 0.0F;
    r.kind = static_cast<std::uint32_t>(classify_intent(text, req.length, &confidence));
    r.confidence_bits = __builtin_bit_cast(std::uint32_t, confidence);
    r.object_begin = static_cast<std::uint32_t>(found.object.begin);
    r.object_len = static_cast<std::uint32_t>(found.object.len);
    r.destination_begin = static_cast<std::uint32_t>(found.destination.begin);
    r.destination_len = static_cast<std::uint32_t>(found.destination.len);
    r.has_goal = found.has_goal ? 1 : 0;
    r.goal = found.goal;
    r.object_confidence_bits = __builtin_bit_cast(std::uint32_t, found.object_confidence);
    r.destination_confidence_bits = __builtin_bit_cast(std::uint32_t, found.destination_confidence);
    r.goal_confidence_bits = __builtin_bit_cast(std::uint32_t, found.goal_confidence);
    return r;
    // NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
}

}  // namespace aios::nn::fs::intent_service

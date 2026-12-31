#pragma once

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/mlp.hpp"
#include "aios/nn/freestanding/slot_model.hpp"

/// Freestanding slot tagging (roadmap M5.34): the trained SlotTagger's tokens, features and weights
/// with no heap and no hosted library, so a kernel user program can find what a request is about.
/// Bit-identical to the hosted slot_tokens, SlotTagger::tag and SlotTagger::extract
/// (tests/unit/freestanding_slots_test.cpp). The caller owns every buffer.
namespace aios::nn::fs {

inline constexpr std::size_t kSlotFeatures = 201;  // must equal aios::nn::kSlotFeatures
inline constexpr std::size_t kSlotTags = 4;        // None, Object, Destination, Goal (aios::nn::SlotTag)
inline constexpr std::uint8_t kTagObject = 1;
inline constexpr std::uint8_t kTagDestination = 2;
inline constexpr std::uint8_t kTagGoal = 3;

/// Feature layout (slot_tagger.cpp): [0,128) the word and its trigrams, [128,160) the previous token,
/// [160,192) the next token, [192,201) shape flags.
inline constexpr std::size_t kSlotSelf = 128;
inline constexpr std::size_t kSlotNeighbour = 32;
inline constexpr std::size_t kSlotShapeAt = kSlotSelf + (2 * kSlotNeighbour);

/// A token or span of the text: bytes [begin, begin + len). len 0 means "none".
struct TextSpan {
    std::size_t begin{0};
    std::size_t len{0};
};

/// What a request names (aios::nn::IntentSlots), as spans of the original text.
struct SlotSpans {
    TextSpan object;
    TextSpan destination;
    bool has_goal{false};
    std::uint64_t goal{0};
    /// IntentSlots' confidences (M5.61): the least token confidence of each span, 0 when absent or
    /// when the caller passed no confidences.
    float object_confidence{0.0F};
    float destination_confidence{0.0F};
    float goal_confidence{0.0F};
};

/// Returned by slot_tokens when the text has more tokens than the caller's buffer.
inline constexpr std::size_t kTooManyTokens = ~std::size_t{0};

namespace slot_detail {

inline constexpr std::uint64_t kBasis = 0xcbf29ce484222325ULL;
inline constexpr std::uint64_t kPrime = 0x100000001b3ULL;

[[nodiscard]] constexpr std::uint64_t mix(std::uint64_t h, char c) noexcept {
    return (h ^ static_cast<unsigned char>(c)) * kPrime;
}

[[nodiscard]] constexpr char lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] constexpr bool digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

[[nodiscard]] constexpr bool all_digits(const char* s, std::size_t n) noexcept {
    if (n == 0) {
        return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (!digit(s[i])) {
            return false;
        }
    }
    return true;
}

/// FNV-1a of the lowercased token, or of `fallback` when there is no token.
[[nodiscard]] inline std::uint64_t word_hash(const char* text, const TextSpan* t, const char* fallback) noexcept {
    std::uint64_t h = kBasis;
    if (t == nullptr) {
        for (const char* p = fallback; *p != '\0'; ++p) {
            h = mix(h, *p);
        }
        return h;
    }
    for (std::size_t i = 0; i < t->len; ++i) {
        h = mix(h, lower(text[t->begin + i]));
    }
    return h;
}

/// The token, lowercased, is into, to, in, under or onto: a destination may follow.
[[nodiscard]] constexpr bool preposition(const char* s, std::size_t n) noexcept {
    const auto is = [&](const char* w) {
        std::size_t k = 0;
        for (; w[k] != '\0'; ++k) {
            if (k == n || lower(s[k]) != w[k]) {
                return false;
            }
        }
        return k == n;
    };
    return is("into") || is("to") || is("in") || is("under") || is("onto");
}

[[nodiscard]] constexpr bool separator(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n';
}

[[nodiscard]] constexpr bool trailing_punct(char c) noexcept {
    return c == ',' || c == '.' || c == '?' || c == '!' || c == ';' || c == ':';
}

}  // namespace slot_detail

/// The tokens of text[0, n) into out[0, cap): runs of non-separator bytes (space, tab, newline) with
/// trailing , . ? ! ; : stripped; empty tokens dropped (aios::nn::slot_tokens). Returns the count, or
/// kTooManyTokens when out is too small.
[[nodiscard]] inline std::size_t slot_tokens(const char* text, std::size_t n, TextSpan* out, std::size_t cap) noexcept {
    std::size_t count = 0;
    std::size_t i = 0;
    while (i < n) {
        while (i < n && slot_detail::separator(text[i])) {
            ++i;
        }
        const std::size_t start = i;
        while (i < n && !slot_detail::separator(text[i])) {
            ++i;
        }
        std::size_t len = i - start;
        while (len > 0 && slot_detail::trailing_punct(text[start + len - 1])) {
            --len;
        }
        if (len == 0) {
            continue;
        }
        if (count == cap) {
            return kTooManyTokens;
        }
        out[count++] = TextSpan{.begin = start, .len = len};
    }
    return count;
}

/// Whether token i of tokens follows a preposition anywhere earlier in the sentence.
[[nodiscard]] inline bool after_preposition(const char* text, const TextSpan* tokens, std::size_t i) noexcept {
    bool after_prep = false;
    for (std::size_t k = 0; k < i; ++k) {
        after_prep = after_prep || slot_detail::preposition(text + tokens[k].begin, tokens[k].len);
    }
    return after_prep;
}

/// The features of token i of tokens[0, count) into out[0, kSlotFeatures), given whether an earlier
/// token is a preposition (after_preposition), so a caller walking the sentence carries it (M5.120).
inline void slot_features(const char* text, const TextSpan* tokens, std::size_t count, std::size_t i, bool after_prep,
                          float* out) noexcept {
    using namespace slot_detail;
    for (std::size_t k = 0; k < kSlotFeatures; ++k) {
        out[k] = 0.0F;
    }
    const TextSpan& t = tokens[i];
    const char* s = text + t.begin;
    // "w:" + word, then every trigram of " " + word + " ".
    std::uint64_t w = mix(mix(kBasis, 'w'), ':');
    for (std::size_t k = 0; k < t.len; ++k) {
        w = mix(w, lower(s[k]));
    }
    out[w % kSlotSelf] = 1.0F;
    const auto padded = [&](std::size_t k) { return k == 0 || k == t.len + 1 ? ' ' : lower(s[k - 1]); };
    for (std::size_t k = 0; k + 3 <= t.len + 2; ++k) {
        out[mix(mix(mix(kBasis, padded(k)), padded(k + 1)), padded(k + 2)) % kSlotSelf] = 1.0F;
    }
    const std::uint64_t prev = word_hash(text, i == 0 ? nullptr : &tokens[i - 1], "<s>");
    const std::uint64_t next = word_hash(text, i + 1 == count ? nullptr : &tokens[i + 1], "</s>");
    out[kSlotSelf + (prev % kSlotNeighbour)] = 1.0F;
    out[kSlotSelf + kSlotNeighbour + (next % kSlotNeighbour)] = 1.0F;

    bool slash = false;
    bool dot = false;
    bool any_digit = false;
    for (std::size_t k = 0; k < t.len; ++k) {
        slash = slash || s[k] == '/';
        dot = dot || s[k] == '.';
        any_digit = any_digit || digit(s[k]);
    }
    const bool path_start = s[0] == '~' || s[0] == '/' || (t.len >= 2 && s[0] == '.' && s[1] == '/');
    const bool number = all_digits(s, t.len) || (s[0] == '#' && all_digits(s + 1, t.len - 1));
    const bool shape[9] = {slash,  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
                           dot,   path_start, number, any_digit, t.len > 8, i == 0, i + 1 == count, after_prep};
    for (std::size_t k = 0; k < 9; ++k) {
        out[kSlotShapeAt + k] = shape[k] ? 1.0F : 0.0F;
    }
}

/// The features of token i of tokens[0, count) into out[0, kSlotFeatures).
inline void slot_features(const char* text, const TextSpan* tokens, std::size_t count, std::size_t i,
                          float* out) noexcept {
    slot_features(text, tokens, count, i, after_preposition(text, tokens, i), out);
}

/// The trained SlotTagger as layer views over the baked blob, built on the stack.
struct SlotModel {
    static constexpr std::size_t kLayers = 2;
    DenseRef layers[kLayers];  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
};

[[nodiscard]] inline SlotModel slot_model() noexcept {
    return {{{.w = kSlotW0, .b = kSlotB0, .in = kSlotFeatures, .out = kSlotHidden},
             {.w = kSlotW1, .b = kSlotB1, .in = kSlotHidden, .out = kSlotTags}}};
}

/// Tokens of text[0, n) into tokens[0, cap) and one tag per token into tags (SlotTagger::tag).
/// When confidences is not null it gets one per token, SlotTagger::confidences bit for bit (M5.61).
/// Returns the token count, or kTooManyTokens. About 1 KiB of stack.
[[nodiscard]] inline std::size_t tag_slots(const char* text, std::size_t n, TextSpan* tokens, std::uint8_t* tags,
                                           std::size_t cap, float* confidences = nullptr) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
    const std::size_t count = slot_tokens(text, n, tokens, cap);
    if (count == kTooManyTokens) {
        return count;
    }
    const SlotModel m = slot_model();
    float x[kSlotFeatures];
    std::uint16_t rows[kSlotFeatures];
    float hidden[kSlotHidden];
    float logits[kSlotTags];
    bool after_prep = false;  // one pass over the sentence (M5.120), as the hosted features_of
    for (std::size_t i = 0; i < count; ++i) {
        slot_features(text, tokens, count, i, after_prep, x);
        after_prep = after_prep || slot_detail::preposition(text + tokens[i].begin, tokens[i].len);
        // The features are one-hot (about 15 of kSlotFeatures set), so the first layer sums only the
        // set rows (M5.121): bit-equal to mlp_forward's matvec because the baked weights are finite
        // (freestanding_slots_test). Then tanh(z + b) and the linear output layer, as mlp_forward.
        std::size_t set = 0;
        for (std::size_t k = 0; k < kSlotFeatures; ++k) {
            if (x[k] != 0.0F) {
                rows[set++] = static_cast<std::uint16_t>(k);
            }
        }
        const DenseRef& first = m.layers[0];
        matvec_rows(x, rows, set, first.w, kSlotHidden, hidden);
        for (std::size_t j = 0; j < kSlotHidden; ++j) {
            hidden[j] = math::tanh(hidden[j] + first.b[j]);
        }
        const bool ran = mlp_forward(&m.layers[1], 1, Act::Tanh, hidden, nullptr, 0, logits);
        const std::size_t best = ran ? argmax(logits, kSlotTags) : 0;  // the baked shapes always run
        tags[i] = static_cast<std::uint8_t>(best);
        if (confidences != nullptr) {
            // As SlotTagger::confidences: 1 / sum_j exp(z_j - z_best), summed in tag order. Logits are
            // read only when the forward pass wrote them.
            float confidence = 0.0F;
            if (ran) {
                float sum = 0.0F;
                for (std::size_t j = 0; j < kSlotTags; ++j) {
                    sum = sum + math::exp(logits[j] - logits[best]);
                }
                confidence = 1.0F / sum;
            }
            confidences[i] = confidence;
        }
    }
    return count;
    // NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
}

/// The first span of each slot (SlotTagger::extract): adjacent tokens with the same tag, from the
/// first token's start to the last one's end. A goal span must be decimal digits (optionally after
/// '#') that fit 64 bits. Returns false when the text has more than cap tokens.
[[nodiscard]] inline bool extract_slots(const char* text, std::size_t n, TextSpan* tokens, std::uint8_t* tags,
                                        std::size_t cap, SlotSpans& out, float* confidences = nullptr) noexcept {
    out = SlotSpans{};
    const std::size_t count = tag_slots(text, n, tokens, tags, cap, confidences);
    const auto least = [confidences](std::size_t from, std::size_t to) {
        if (confidences == nullptr) {
            return 0.0F;
        }
        float m = confidences[from];
        for (std::size_t k = from + 1; k < to; ++k) {
            m = confidences[k] < m ? confidences[k] : m;
        }
        return m;
    };
    if (count == kTooManyTokens) {
        return false;
    }
    bool seen_object = false;
    bool seen_destination = false;
    bool seen_goal = false;
    std::size_t i = 0;
    while (i < count) {
        const std::uint8_t t = tags[i];
        std::size_t j = i + 1;
        while (j < count && tags[j] == t) {
            ++j;
        }
        const TextSpan span{.begin = tokens[i].begin, .len = tokens[j - 1].begin + tokens[j - 1].len - tokens[i].begin};
        if (t == kTagObject && !seen_object) {
            out.object = span;
            out.object_confidence = least(i, j);
            seen_object = true;
        } else if (t == kTagDestination && !seen_destination) {
            out.destination = span;
            out.destination_confidence = least(i, j);
            seen_destination = true;
        } else if (t == kTagGoal && !seen_goal) {
            seen_goal = true;
            const char* d = text + span.begin;
            std::size_t len = span.len;
            if (len > 0 && d[0] == '#') {
                ++d;
                --len;
            }
            std::uint64_t v = 0;
            bool ok = slot_detail::all_digits(d, len);
            for (std::size_t k = 0; ok && k < len; ++k) {
                const auto digit = static_cast<std::uint64_t>(d[k] - '0');
                ok = v <= (~std::uint64_t{0} - digit) / 10;
                v = (v * 10) + digit;
            }
            if (ok) {
                out.has_goal = true;
                out.goal = v;
                out.goal_confidence = least(i, j);
            }
        }
        i = j;
    }
    return true;
}

}  // namespace aios::nn::fs

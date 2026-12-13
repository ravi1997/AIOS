#pragma once

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/intent_model.hpp"
#include "aios/nn/freestanding/mlp.hpp"

/// Freestanding intent classification (roadmap M5.24b): the trained IntentClassifier's features and
/// weights with no heap and no hosted library, for the kernel's user programs. Bit-identical to the
/// hosted text_features and IntentClassifier::classify (tests/unit/freestanding_intent_test.cpp).
namespace aios::nn::fs {

inline constexpr std::size_t kIntentFeatures = 128;  // must equal aios::nn::kIntentFeatures
inline constexpr std::size_t kIntentKinds = 5;       // must equal aios::nn::kIntentKinds

namespace detail {

inline constexpr std::uint64_t kFnvBasis = 0xcbf29ce484222325ULL;
inline constexpr std::uint64_t kFnvPrime = 0x100000001b3ULL;

[[nodiscard]] constexpr std::uint64_t fnv(std::uint64_t h, char c) noexcept {
    return (h ^ static_cast<unsigned char>(c)) * kFnvPrime;
}

/// Streams one word into the features without buffering it: the FNV-1a of "w:" + word, and every
/// character trigram of " " + word + " " through a two-character window.
class WordFeatures {
public:
    explicit WordFeatures(float* out) noexcept : out_(out) {}

    void push(char c) noexcept {  // c is a lowercase word character
        if (!in_word_) {
            in_word_ = true;
            word_ = fnv(fnv(kFnvBasis, 'w'), ':');
            p1_ = ' ';
            seen_ = 1;
        }
        word_ = fnv(word_, c);
        window(c);
    }

    void flush() noexcept {
        if (!in_word_) {
            return;
        }
        window(' ');
        set(word_);
        in_word_ = false;
    }

private:
    void set(std::uint64_t h) noexcept { out_[h % kIntentFeatures] = 1.0F; }

    void window(char c) noexcept {
        if (seen_ >= 2) {
            set(fnv(fnv(fnv(kFnvBasis, p2_), p1_), c));
        }
        p2_ = p1_;
        p1_ = c;
        ++seen_;
    }

    float* out_;
    std::uint64_t word_{0};
    std::size_t seen_{0};
    char p2_{0};
    char p1_{0};
    bool in_word_{false};
};

}  // namespace detail

/// The hashed bag of features of text[0, n) into out[0, kIntentFeatures): 1 where any lowercase
/// ASCII word or " word " trigram hashes, else 0 (aios::nn::text_features). No length limit.
inline void intent_features(const char* text, std::size_t n, float* out) noexcept {
    for (std::size_t i = 0; i < kIntentFeatures; ++i) {
        out[i] = 0.0F;
    }
    detail::WordFeatures word(out);
    for (std::size_t i = 0; i < n; ++i) {
        char c = text[i];
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '\'') {
            word.push(c);
        } else {
            word.flush();
        }
    }
    word.flush();
}

/// FNV-1a over the little-endian bytes of every parameter, layer by layer (w then b): Mlp::param_hash.
[[nodiscard]] inline std::uint64_t param_hash(const DenseRef* layers, std::size_t n) noexcept {
    std::uint64_t h = detail::kFnvBasis;
    auto mix = [&h](const float* v, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            auto bits = __builtin_bit_cast(std::uint32_t, v[i]);
            for (int b = 0; b < 4; ++b) {
                h = (h ^ (bits & 0xffU)) * detail::kFnvPrime;
                bits >>= 8U;
            }
        }
    };
    for (std::size_t l = 0; l < n; ++l) {
        mix(layers[l].w, layers[l].in * layers[l].out);
        mix(layers[l].b, layers[l].out);
    }
    return h;
}

/// The trained classifier as layer views over the baked blob. Built on the stack, so a user image
/// keeps only .rodata (no relocated pointer tables).
struct IntentModel {
    static constexpr std::size_t kLayers = 2;
    DenseRef layers[kLayers];  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
};

[[nodiscard]] inline IntentModel intent_model() noexcept {
    return {{{.w = kIntentW0, .b = kIntentB0, .in = kIntentFeatures, .out = kIntentHidden},
             {.w = kIntentW1, .b = kIntentB1, .in = kIntentHidden, .out = kIntentKinds}}};
}

/// The IntentKind index (Find=0 ... Cancel=4) of text[0, n): IntentClassifier::classify(text).kind.
/// About 0.7 KiB of stack.
[[nodiscard]] inline std::size_t classify_intent(const char* text, std::size_t n) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
    float x[kIntentFeatures];
    float scratch[2 * kIntentHidden];
    float logits[kIntentKinds];
    intent_features(text, n, x);
    const IntentModel m = intent_model();
    if (!mlp_forward(m.layers, IntentModel::kLayers, Act::Tanh, x, scratch, 2 * kIntentHidden, logits)) {
        return 0;  // unreachable: the baked shapes are consistent
    }
    return argmax(logits, kIntentKinds);
    // NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
}

}  // namespace aios::nn::fs

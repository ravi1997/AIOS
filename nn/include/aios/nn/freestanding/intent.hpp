#pragma once

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/intent_model.hpp"
#include "aios/nn/freestanding/mlp.hpp"
#include "aios/nn/math.hpp"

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

/// The classifier's logits of text[0, n) into logits[0, kIntentKinds). The features are a sparse
/// bag of hashed words and trigrams (about 23 of kIntentFeatures set), so the first layer sums only
/// the set rows through matvec_rows (M5.123): bit-equal to mlp_forward's dense pass because the baked
/// weights are finite (freestanding_intent_test). Then tanh(z + b) and the linear output layer.
inline void intent_logits(const char* text, std::size_t n, float* logits) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-pro-bounds-constant-array-index)
    float x[kIntentFeatures];
    std::uint16_t rows[kIntentFeatures];
    float hidden[kIntentHidden];
    intent_features(text, n, x);
    std::size_t set = 0;
    for (std::size_t k = 0; k < kIntentFeatures; ++k) {
        if (x[k] != 0.0F) {
            rows[set++] = static_cast<std::uint16_t>(k);
        }
    }
    const IntentModel m = intent_model();
    const DenseRef& first = m.layers[0];
    matvec_rows(x, rows, set, first.w, kIntentHidden, hidden);
    for (std::size_t j = 0; j < kIntentHidden; ++j) {
        hidden[j] = math::tanh(hidden[j] + first.b[j]);
    }
    (void)mlp_forward(&m.layers[1], 1, Act::Tanh, hidden, nullptr, 0, logits);  // the baked shapes always run
    // NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-pro-bounds-constant-array-index)
}

/// The IntentKind index (Find=0 ... Cancel=4) of text[0, n): IntentClassifier::classify(text).kind.
/// When confidence is not null it gets classify(text).confidence, bit for bit (M5.54). About 0.7 KiB
/// of stack.
[[nodiscard]] inline std::size_t classify_intent(const char* text, std::size_t n,
                                                 float* confidence = nullptr) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-pro-bounds-constant-array-index)
    float logits[kIntentKinds];
    intent_logits(text, n, logits);
    const std::size_t best = argmax(logits, kIntentKinds);
    if (confidence != nullptr) {
        // As the hosted classifier: 1 / sum_j exp(z_j - z_best), summed in index order.
        float s = 0.0F;
        for (std::size_t j = 0; j < kIntentKinds; ++j) {
            s = s + math::exp(logits[j] - logits[best]);
        }
        *confidence = 1.0F / s;
    }
    return best;
    // NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-pro-bounds-constant-array-index)
}

}  // namespace aios::nn::fs

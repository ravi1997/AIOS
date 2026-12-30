#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/freestanding/intent.hpp"
#include "aios/nn/intent_classifier.hpp"

using namespace aios::nn;

static_assert(fs::kIntentFeatures == kIntentFeatures && fs::kIntentKinds == kIntentKinds);

namespace {

const IntentClassifier& trained() {
    static const IntentClassifier c = IntentClassifier::train_default();
    return c;
}

std::array<float, fs::kIntentFeatures> fs_features(std::string_view text) {
    std::array<float, fs::kIntentFeatures> out{};
    out.fill(-1.0F);  // every bucket must be written
    fs::intent_features(text.data(), text.size(), out.data());
    return out;
}

}  // namespace

TEST_CASE("freestanding features equal the hosted text_features bit for bit") {
    const std::string long_word(5000, 'q');
    const std::vector<std::string> texts = {
        "",
        "a",
        "find my notes about the kernel",
        "  Hello,   WORLD!!  ",
        "don't stop: it's 42 o'clock",
        "x\ty\nz",
        "caf\xc3\xa9 na\xc3\xafve",
        long_word,
        "mixed " + long_word + " tail",
    };
    for (const std::string& t : texts) {
        CAPTURE(t.substr(0, 40));
        const std::vector<float> hosted = text_features(t);
        const auto mine = fs_features(t);
        REQUIRE(hosted.size() == mine.size());
        for (std::size_t i = 0; i < mine.size(); ++i) {
            CHECK(std::bit_cast<std::uint32_t>(mine.at(i)) == std::bit_cast<std::uint32_t>(hosted[i]));
        }
    }
}

TEST_CASE("the baked weight blob is exactly the trained classifier") {
    const fs::IntentModel m = fs::intent_model();
    CHECK(fs::param_hash(&m.layers[0], fs::IntentModel::kLayers) == trained().model_hash());
    CHECK(fs::kIntentModelHash == trained().model_hash());
    const auto layers = trained().net().layers();
    REQUIRE(layers.size() == fs::IntentModel::kLayers);
    for (std::size_t l = 0; l < layers.size(); ++l) {  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
        CHECK(m.layers[l].in == layers[l].w.shape()[0]);
        CHECK(m.layers[l].out == layers[l].w.shape()[1]);
    }
}

TEST_CASE("freestanding classification agrees with the hosted classifier") {
    const std::array<const char*, 12> texts = {
        "where did I put the tax forms",
        "look up the slides from monday",
        "clean up the downloads folder",
        "group my pictures into folders by year",
        "how busy is the machine right now",
        "show me the memory usage",
        "why did you move my file",
        "explain the last decision",
        "stop doing that",
        "abort the current task",
        "",
        "zzz qqq",
    };
    for (const char* t : texts) {
        CAPTURE(t);
        const std::string_view s(t);
        CHECK(fs::classify_intent(s.data(), s.size()) == static_cast<std::size_t>(trained().classify(s).kind));
    }
}

TEST_CASE("freestanding confidence is the hosted classifier's, bit for bit (M5.54)") {
    for (const std::string_view t : {"stop doing that", "show me the memory usage", "", "zzz qqq", "cancel goal 42"}) {
        CAPTURE(t);
        float confidence = -1.0F;
        const std::size_t kind = fs::classify_intent(t.data(), t.size(), &confidence);
        const auto hosted = trained().classify(t);
        CHECK(kind == static_cast<std::size_t>(hosted.kind));
        CHECK(std::bit_cast<std::uint32_t>(confidence) == std::bit_cast<std::uint32_t>(hosted.confidence));
    }
}

TEST_CASE("the baked intent weights are finite, so classify_intent may skip zero features (M5.123)") {
    const fs::IntentModel m = fs::intent_model();
    for (const fs::DenseRef& d : m.layers) {
        for (std::size_t i = 0; i < d.in * d.out; ++i) {
            CHECK(std::isfinite(d.w[i]));  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        }
    }
}

TEST_CASE("classify_intent's sparse first layer equals the dense mlp_forward bit for bit (M5.123)") {
    const fs::IntentModel m = fs::intent_model();
    for (const std::string_view text :
         {"where did I put the tax forms", "", "x", "Move ~/a.pdf INTO ./b, please!", "cancel goal 42"}) {
        CAPTURE(text);
        std::array<float, fs::kIntentFeatures> x{};
        fs::intent_features(text.data(), text.size(), x.data());
        std::array<float, 2 * fs::kIntentHidden> scratch{};
        std::array<float, fs::kIntentKinds> dense{};
        REQUIRE(fs::mlp_forward(m.layers, fs::IntentModel::kLayers, fs::Act::Tanh, x.data(), scratch.data(),
                                scratch.size(), dense.data()));
        std::array<float, fs::kIntentKinds> sparse{};
        fs::intent_logits(text.data(), text.size(), sparse.data());
        for (std::size_t j = 0; j < fs::kIntentKinds; ++j) {
            CHECK(std::bit_cast<std::uint32_t>(sparse.at(j)) == std::bit_cast<std::uint32_t>(dense.at(j)));
        }
    }
}

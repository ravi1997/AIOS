// M5.34: the freestanding slot tagger matches the hosted SlotTagger token for token.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/freestanding/slots.hpp"
#include "aios/nn/slot_tagger.hpp"

using namespace aios::nn;

static_assert(fs::kSlotFeatures == kSlotFeatures && fs::kSlotTags == kSlotTags);
static_assert(fs::kTagObject == static_cast<std::uint8_t>(SlotTag::Object));
static_assert(fs::kTagDestination == static_cast<std::uint8_t>(SlotTag::Destination));
static_assert(fs::kTagGoal == static_cast<std::uint8_t>(SlotTag::Goal));

namespace {

constexpr std::size_t kCap = 64;

const std::vector<std::string>& texts() {
    static const std::vector<std::string> t = {
        "",
        "   ",
        "find the budget",
        "Archive The Report Draft, please.",
        "move ~/downloads/a.pdf into ~/docs",
        "put scan.pdf in ./archive!",
        "cancel goal 42",
        "stop goal #15 now",
        "abort goal 99999999999999999999999",
        "read object#3",
        "why did goal 21 fail?",
        "how much disk space is left",
        "copy plan.txt\tinto\n./archive;",
        "x , . ? y",
        "send the minutes to the team",
        "caf\xc3\xa9 na\xc3\xafve /etc/hosts",
    };
    return t;
}

}  // namespace

TEST_CASE("freestanding tokens equal the hosted slot_tokens") {
    for (const std::string& t : texts()) {
        CAPTURE(t);
        std::array<fs::TextSpan, kCap> toks{};
        const std::size_t n = fs::slot_tokens(t.data(), t.size(), toks.data(), toks.size());
        const auto hosted = slot_tokens(t);
        REQUIRE(n == hosted.size());
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(std::string_view(t).substr(toks.at(i).begin, toks.at(i).len) == hosted[i]);
        }
    }
}

TEST_CASE("freestanding tags and slots equal the hosted SlotTagger") {
    const SlotTagger& hosted = SlotTagger::default_model();
    for (const std::string& t : texts()) {
        CAPTURE(t);
        std::array<fs::TextSpan, kCap> toks{};
        std::array<std::uint8_t, kCap> tags{};
        const std::size_t n = fs::tag_slots(t.data(), t.size(), toks.data(), tags.data(), kCap);
        const auto want = hosted.tag(t);
        REQUIRE(n == want.size());
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(tags.at(i) == static_cast<std::uint8_t>(want[i]));
        }
        fs::SlotSpans got;
        REQUIRE(fs::extract_slots(t.data(), t.size(), toks.data(), tags.data(), kCap, got));
        const IntentSlots slots = hosted.extract(t);
        CHECK(std::string_view(t).substr(got.object.begin, got.object.len) == slots.object);
        CHECK(std::string_view(t).substr(got.destination.begin, got.destination.len) == slots.destination);
        CHECK(got.has_goal == slots.goal.has_value());
        if (slots.goal) {
            CHECK(got.goal == *slots.goal);
        }
    }
}

TEST_CASE("slot confidences equal the hosted SlotTagger's, bit for bit (M5.61)") {
    const SlotTagger& hosted = SlotTagger::default_model();
    for (const std::string& t : texts()) {
        CAPTURE(t);
        std::array<fs::TextSpan, kCap> toks{};
        std::array<std::uint8_t, kCap> tags{};
        std::array<float, kCap> conf{};
        const std::size_t n = fs::tag_slots(t.data(), t.size(), toks.data(), tags.data(), kCap, conf.data());
        const auto want = hosted.confidences(t);
        REQUIRE(n == want.size());
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(std::bit_cast<std::uint32_t>(conf.at(i)) == std::bit_cast<std::uint32_t>(want[i]));
            CHECK(conf.at(i) > 0.0F);
            CHECK(conf.at(i) <= 1.0F);
        }
        fs::SlotSpans got;
        REQUIRE(fs::extract_slots(t.data(), t.size(), toks.data(), tags.data(), kCap, got, conf.data()));
        const IntentSlots slots = hosted.extract(t);
        CHECK(std::bit_cast<std::uint32_t>(got.object_confidence) ==
              std::bit_cast<std::uint32_t>(slots.object_confidence));
        CHECK(std::bit_cast<std::uint32_t>(got.destination_confidence) ==
              std::bit_cast<std::uint32_t>(slots.destination_confidence));
        CHECK(std::bit_cast<std::uint32_t>(got.goal_confidence) == std::bit_cast<std::uint32_t>(slots.goal_confidence));
        // A slot's confidence is its least sure token's; an absent slot has none.
        CHECK((slots.object.empty() ? slots.object_confidence == 0.0F : slots.object_confidence > 0.0F));
        CHECK((slots.destination.empty() ? slots.destination_confidence == 0.0F : slots.destination_confidence > 0.0F));
        CHECK((slots.goal ? slots.goal_confidence > 0.0F : slots.goal_confidence == 0.0F));
        // The object's confidence is the least of its first run's token confidences.
        const auto tags_hosted = hosted.tag(t);
        const auto first = std::find(tags_hosted.begin(), tags_hosted.end(), SlotTag::Object);
        if (first != tags_hosted.end()) {
            auto i = static_cast<std::size_t>(first - tags_hosted.begin());
            float least = want[i];
            for (; i < tags_hosted.size() && tags_hosted[i] == SlotTag::Object; ++i) {
                least = std::min(least, want[i]);
            }
            CHECK(std::bit_cast<std::uint32_t>(slots.object_confidence) == std::bit_cast<std::uint32_t>(least));
        }
    }
}

TEST_CASE("features carried along the sentence equal the per-token scan (M5.120)") {
    const std::string t = "copy scan.pdf INTO ./archive under Docs onto x";
    std::array<fs::TextSpan, kCap> toks{};
    const std::size_t n = fs::slot_tokens(t.data(), t.size(), toks.data(), toks.size());
    REQUIRE(n == 8);
    bool carried = false;
    for (std::size_t i = 0; i < n; ++i) {
        CAPTURE(i);
        CHECK(fs::after_preposition(t.data(), toks.data(), i) == carried);
        std::array<float, fs::kSlotFeatures> scanned{};
        std::array<float, fs::kSlotFeatures> walked{};
        fs::slot_features(t.data(), toks.data(), n, i, scanned.data());
        fs::slot_features(t.data(), toks.data(), n, i, carried, walked.data());
        CHECK(std::ranges::equal(scanned, walked));
        const std::string_view word = std::string_view(t).substr(toks.at(i).begin, toks.at(i).len);
        carried = carried || word == "INTO" || word == "under" || word == "onto";
    }
    CHECK(!fs::after_preposition(t.data(), toks.data(), 2));
    CHECK(fs::after_preposition(t.data(), toks.data(), 4));
}

TEST_CASE("the baked slot blob is exactly the trained tagger") {
    const fs::SlotModel m = fs::slot_model();
    CHECK(fs::param_hash(&m.layers[0], fs::SlotModel::kLayers) == SlotTagger::default_model().model_hash());
    CHECK(fs::kSlotModelHash == SlotTagger::default_model().model_hash());
}

TEST_CASE("the baked slot weights are finite, so tag_slots may skip zero features (M5.121)") {
    const fs::SlotModel m = fs::slot_model();
    for (const fs::DenseRef& d : m.layers) {
        for (std::size_t i = 0; i < d.in * d.out; ++i) {
            CHECK(std::isfinite(d.w[i]));  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        }
    }
}

TEST_CASE("too many tokens for the caller's buffer is refused") {
    const std::string_view t = "a b c d";
    std::array<fs::TextSpan, 3> toks{};
    std::array<std::uint8_t, 3> tags{};
    CHECK(fs::slot_tokens(t.data(), t.size(), toks.data(), toks.size()) == fs::kTooManyTokens);
    fs::SlotSpans out;
    CHECK_FALSE(fs::extract_slots(t.data(), t.size(), toks.data(), tags.data(), toks.size(), out));
}

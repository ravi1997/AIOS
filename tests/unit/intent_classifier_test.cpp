#include "aios/nn/intent_classifier.hpp"

#include <bit>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include <doctest/doctest.h>

#include "aios/core/judge.hpp"
#include "aios/nn/avx2_ops.hpp"

using namespace aios;
using nn::IntentKind;

namespace {

const nn::IntentClassifier& classifier() {
    static const nn::IntentClassifier c = nn::IntentClassifier::train_default();
    return c;
}

core::Claim intent_claim(std::string text, core::Label label = core::kTrusted) {
    core::Claim c{};
    c.id = core::ClaimId{42};
    c.predicate = "intent";
    c.object = std::move(text);
    c.status = core::EpistemicStatus::UserAsserted;
    c.label = label;
    return c;
}

constexpr core::Budget kEnough{.cpu_ns = 10'000'000, .memory_bytes = 1'000'000, .tokens = 0};

}  // namespace

static_assert(core::Judge<nn::IntentClassifier>);

TEST_CASE("features are a pure function of the text, case-insensitive") {
    CHECK(nn::text_features("Find my notes") == nn::text_features("find MY notes"));
    CHECK(nn::text_features("find my notes") != nn::text_features("delete my notes"));
    CHECK(nn::text_features("").size() == nn::kIntentFeatures);
}

TEST_CASE("classifier fits its training set") {
    CHECK(classifier().training_accuracy() == 1.0F);
}

TEST_CASE("classifier generalises to phrasings it never saw") {
    const std::pair<const char*, IntentKind> held_out[] = {
        {"where did I put the tax forms", IntentKind::Find},
        {"look up the slides from monday", IntentKind::Find},
        {"clean up the downloads folder", IntentKind::Organize},
        {"group my pictures into folders by year", IntentKind::Organize},
        {"how busy is the machine right now", IntentKind::Status},
        {"show me the memory usage", IntentKind::Status},
        {"why did you move my file", IntentKind::Explain},
        {"explain the last decision", IntentKind::Explain},
        {"stop doing that", IntentKind::Cancel},
        {"abort the current task", IntentKind::Cancel},
    };
    int correct = 0;
    for (const auto& [text, kind] : held_out) {
        const auto p = classifier().classify(text);
        CAPTURE(text);
        if (p.kind == kind) ++correct;
    }
    CHECK(correct >= 8);
}

TEST_CASE("the judge proposes an intent kind justified by the intent claim") {
    nn::IntentClassifier judge = classifier();
    const auto p = judge.judge(core::ContextView({intent_claim("please cancel the backup")}, {}), kEnough);
    REQUIRE(p.has_value());
    CHECK(p->value == IntentKind::Cancel);
    REQUIRE(p->confidence.has_value());
    CHECK(*p->confidence > 0.5F);
    CHECK(*p->confidence <= 1.0F);
    CHECK(p->justification == std::vector<core::ClaimId>{core::ClaimId{42}});
    CHECK(p->judge == core::JudgeId{judge.model_hash()});
    CHECK_FALSE(p->label.tainted());
}

TEST_CASE("the proposal inherits the taint of the claim it read") {
    nn::IntentClassifier judge = classifier();
    const auto p = judge.judge(core::ContextView({intent_claim("find the report", core::kUntrusted)}, {}), kEnough);
    REQUIRE(p.has_value());
    CHECK(p->label.tainted());
}

TEST_CASE("no intent claim means no answer, and a small budget is refused") {
    nn::IntentClassifier judge = classifier();
    core::Claim other = intent_claim("find the report");
    other.predicate = "status";
    CHECK(judge.judge(core::ContextView({other}, {}), kEnough).error().code == core::JudgeErrorCode::NoAnswer);
    CHECK(judge.judge(core::ContextView({intent_claim("find it")}, {}), core::Budget{1, 0, 0}).error().code ==
          core::JudgeErrorCode::OverBudget);
}

TEST_CASE("memory is charged and input size is bounded before any feature extraction") {
    const nn::IntentClassifier judge = classifier();
    const core::ContextView view({intent_claim("find it")}, {});
    CHECK(nn::IntentClassifier::kCost.memory_bytes > 0);
    const core::Budget no_memory{.cpu_ns = 10'000'000, .memory_bytes = 0, .tokens = 0};
    CHECK(judge.judge(view, no_memory).error().code == core::JudgeErrorCode::OverBudget);
    CHECK(judge.judge(view, kEnough).has_value());
    const std::string huge(nn::IntentClassifier::kMaxTextBytes + 1, 'a');
    CHECK(judge.judge(core::ContextView({intent_claim(huge)}, {}), kEnough).error().code ==
          core::JudgeErrorCode::OverBudget);
    const std::string max_len(nn::IntentClassifier::kMaxTextBytes, 'a');
    CHECK(judge.judge(core::ContextView({intent_claim(max_len)}, {}), kEnough).has_value());
}

TEST_CASE("training is reproducible: the model hash is pinned") {
    CHECK(nn::IntentClassifier::train_default().model_hash() == classifier().model_hash());
    CHECK(classifier().model_hash() == 0x81d7a16ec3f631f3ULL);  // golden; changes only when the model or data changes
}

TEST_CASE("classify gives AVX2's bits on the reference backend, which skips zero features (M5.125)") {
    const auto& c = classifier();
    REQUIRE(c.net().first_layer_finite());
    for (const std::string_view text : {"find my tax files", "what is running now", "stop goal 7", "", "x"}) {
        CAPTURE(text);
        const auto fast = c.classify(text);
        nn::IntentClassifier::Prediction ref{};
        {
            const nn::avx2::ForceReference force;
            ref = c.classify(text);
        }
        CHECK(ref.kind == fast.kind);
        CHECK(std::bit_cast<std::uint32_t>(ref.confidence) == std::bit_cast<std::uint32_t>(fast.confidence));
    }
}

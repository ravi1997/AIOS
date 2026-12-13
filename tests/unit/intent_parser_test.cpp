#include "aios/nn/intent_parser.hpp"

#include <string>
#include <utility>

#include <doctest/doctest.h>

#include "aios/core/judge.hpp"

using namespace aios;
using nn::IntentKind;

namespace {

const nn::IntentParser& parser() {
    static const nn::IntentParser p = nn::IntentParser::train_default();
    return p;
}

core::Claim intent_claim(std::string text, core::Label label = core::kTrusted,
                         core::EpistemicStatus status = core::EpistemicStatus::UserAsserted) {
    core::Claim c{};
    c.id = core::ClaimId{42};
    c.predicate = "intent";
    c.object = std::move(text);
    c.status = status;
    c.label = label;
    return c;
}

constexpr core::Budget kEnough{.cpu_ns = 10'000'000, .memory_bytes = 1'000'000, .tokens = 0};

}  // namespace

static_assert(core::Judge<nn::IntentParser>);

TEST_CASE("a request is parsed into its kind and its slots") {
    auto p = parser().parse("move ~/downloads/scan.pdf into ~/archive");
    CHECK(p.kind == IntentKind::Organize);
    CHECK(p.slots.object == "~/downloads/scan.pdf");
    CHECK(p.slots.destination == "~/archive");

    p = parser().parse("cancel goal 17");
    CHECK(p.kind == IntentKind::Cancel);
    CHECK(p.slots.goal == 17U);
}

TEST_CASE("as a judge it proposes from the user's own request and keeps its label") {
    const auto p = parser().judge(core::ContextView({intent_claim("find ~/work/plan.md")}, {}), kEnough);
    REQUIRE(p.has_value());
    CHECK(p->value.kind == IntentKind::Find);
    CHECK(p->value.slots.object == "~/work/plan.md");
    REQUIRE(p->confidence.has_value());
    CHECK(p->justification == std::vector<core::ClaimId>{core::ClaimId{42}});
    CHECK(p->judge == core::JudgeId{parser().model_hash()});
    CHECK(p->cost == nn::IntentParser::kCost);

    const auto tainted =
        parser().judge(core::ContextView({intent_claim("find ~/x.txt", core::kUntrusted)}, {}), kEnough);
    REQUIRE(tainted.has_value());
    CHECK(tainted->label.tainted());
}

TEST_CASE("text that is not the user's own request is not an intent") {
    const auto inferred = intent_claim("delete ~/everything", core::kTrusted, core::EpistemicStatus::Derived);
    CHECK(parser().judge(core::ContextView({inferred}, {}), kEnough).error().code == core::JudgeErrorCode::NoAnswer);
}

TEST_CASE("over-budget requests are refused") {
    const core::ContextView view({intent_claim("find it")}, {});
    CHECK(parser().judge(view, core::Budget{1, 0, 0}).error().code == core::JudgeErrorCode::OverBudget);
    std::string many;
    for (std::size_t i = 0; i <= nn::IntentParser::kMaxSlotTokens; ++i) {
        many += "w ";
    }
    CHECK(parser().judge(core::ContextView({intent_claim(many)}, {}), kEnough).error().code ==
          core::JudgeErrorCode::OverBudget);
    many.resize(2 * nn::IntentParser::kMaxSlotTokens);  // exactly the limit
    CHECK(parser().judge(core::ContextView({intent_claim(many)}, {}), kEnough).has_value());
}

TEST_CASE("the parser hash names both models and is reproducible") {
    CHECK(parser().model_hash() != nn::IntentClassifier::train_default().model_hash());
    CHECK(parser().model_hash() != nn::SlotTagger::default_model().model_hash());
    CHECK(nn::IntentParser::train_default().model_hash() == parser().model_hash());
}

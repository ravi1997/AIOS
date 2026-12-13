#include "aios/nn/command_completer.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <doctest/doctest.h>

#include "aios/core/judge.hpp"
#include "aios/nn/model_file.hpp"
#include "aios/nn/model_registry.hpp"
#include "aios/nn/transformer.hpp"

using namespace aios;

namespace {

const nn::CommandCompleter& completer() {
    static const nn::CommandCompleter c = nn::CommandCompleter::train_default();
    return c;
}

core::Claim prefix_claim(std::string text, core::Label label = core::kTrusted) {
    core::Claim c{};
    c.id = core::ClaimId{7};
    c.predicate = "command_prefix";
    c.object = std::move(text);
    c.status = core::EpistemicStatus::UserAsserted;
    c.label = label;
    return c;
}

constexpr core::Budget kEnough{.cpu_ns = 100'000'000, .memory_bytes = 10'000'000, .tokens = 1'000};

}  // namespace

static_assert(core::Judge<nn::CommandCompleter>);

TEST_CASE("the trained completer finishes commands from its corpus") {
    const auto text = [](std::string_view prefix) {
        const auto c = completer().complete(prefix);
        REQUIRE(c.has_value());
        return c ? c->text : std::string();  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
    };
    CHECK(text("make b") == "uild");
    CHECK(text("cat r") == "eadme");
    CHECK(text("git st") == "atus");
    // A complete line completes to nothing.
    CHECK(text("make test").empty());
    const auto make = completer().complete("make b");
    REQUIRE(make.has_value());
    if (make) {
        CHECK(make->confidence > 0.5F);
        CHECK(make->confidence <= 1.0F);
    }
}

TEST_CASE("training is deterministic: the completer's model hash is pinned") {
    const nn::CommandCompleter again = nn::CommandCompleter::train_default();
    CHECK(again.model_hash() == completer().model_hash());
    CHECK(completer().model_hash() == nn::model_file_hash(nn::save_model(completer().model())));
    // Identical under GCC -O3, Clang and GCC -march=x86-64-v3; re-pin only if all three agree.
    CHECK(completer().model_hash() == 14516852292690723592ULL);
}

TEST_CASE("prefixes outside the alphabet or too long for the context are refused") {
    CHECK_FALSE(completer().complete("MAKE").has_value());
    CHECK_FALSE(completer().complete("ls\nrm").has_value());
    const std::string longest(completer().max_prefix(), 'l');
    CHECK(completer().complete(longest).has_value());
    CHECK_FALSE(completer().complete(longest + "l").has_value());
}

TEST_CASE("a model with another vocabulary is refused") {
    const nn::TransformerConfig wrong{.vocab = 5, .d_model = 8, .n_heads = 2, .d_ff = 8, .n_layers = 1, .max_seq = 8};
    CHECK_THROWS_AS(nn::CommandCompleter(nn::TinyTransformer(wrong, 1)), std::invalid_argument);
}

TEST_CASE("as a Judge it proposes a completion justified by the prefix claim") {
    const core::ContextView view({prefix_claim("make b", core::kUntrusted)}, kEnough);
    const auto p = completer().judge(view, kEnough);
    REQUIRE(p.has_value());
    CHECK(p->value == "uild");
    CHECK(p->justification == std::vector<core::ClaimId>{core::ClaimId{7}});
    CHECK(p->label == core::kUntrusted);
    CHECK(p->judge == core::JudgeId{completer().model_hash()});
    CHECK(p->cost == nn::CommandCompleter::kCost);
    const auto direct = completer().complete("make b");
    const std::optional<float> confidence = p->confidence;
    REQUIRE(confidence.has_value());
    REQUIRE(direct.has_value());
    if (confidence && direct) {
        CHECK(*confidence == direct->confidence);
    }
}

TEST_CASE("the judge refuses missing claims, small budgets and bad prefixes") {
    core::Claim inferred = prefix_claim("make b");
    inferred.status = core::EpistemicStatus::Derived;
    const core::ContextView none({inferred}, kEnough);
    CHECK(completer().judge(none, kEnough).error().code == core::JudgeErrorCode::NoAnswer);

    const core::ContextView view({prefix_claim("make b")}, kEnough);
    CHECK(completer().judge(view, core::Budget{}).error().code == core::JudgeErrorCode::OverBudget);

    const core::ContextView odd({prefix_claim("MAKE")}, kEnough);
    CHECK(completer().judge(odd, kEnough).error().code == core::JudgeErrorCode::NoAnswer);
    const core::ContextView longer({prefix_claim(std::string(completer().max_prefix() + 1, 'l'))}, kEnough);
    CHECK(completer().judge(longer, kEnough).error().code == core::JudgeErrorCode::OverBudget);
}

TEST_CASE("registered by model hash, its proposals resolve to the exact model") {
    nn::ModelRegistry<std::string> registry;
    const core::JudgeId id{completer().model_hash()};
    REQUIRE(registry
                .add("command-completer", 1, id,
                     [](const core::ContextView& v, core::Budget b) { return completer().judge(v, b); })
                .has_value());
    const core::ContextView view({prefix_claim("cat r")}, kEnough);
    const auto p = registry.judge("command-completer", view, kEnough);
    REQUIRE(p.has_value());
    CHECK(p->value == "eadme");
    const auto info = registry.find(p->judge);
    REQUIRE(info.has_value());
    if (info) {
        CHECK(info->name == "command-completer");
    }
}

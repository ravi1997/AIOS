#include "aios/nn/model_registry.hpp"

#include <cstdint>
#include <string>
#include <vector>

#include <doctest/doctest.h>

using namespace aios;
using nn::ModelRegistry;
using nn::RegistryError;

namespace {

using Result = std::expected<core::Proposal<int>, core::JudgeError>;

/// A judge that answers `value` and (wrongly, on purpose) claims JudgeId 999.
ModelRegistry<int>::Fn answers(int value) {
    return [value](const core::ContextView& /*view*/, core::Budget budget) -> Result {
        return core::Proposal<int>{.value = value,
                                   .confidence = 0.9F,
                                   .justification = {},
                                   .label = core::kTrusted,
                                   .cost = budget,
                                   .judge = core::JudgeId{999}};
    };
}

const core::ContextView kView({}, {});
constexpr core::Budget kBudget{.cpu_ns = 100, .memory_bytes = 100, .tokens = 0};

}  // namespace

TEST_CASE("the first version registered under a name is active, and proposals name the model that ran") {
    ModelRegistry<int> reg;
    REQUIRE(reg.add("intent", 1, core::JudgeId{0xA1}, answers(1)).has_value());
    REQUIRE(reg.add("intent", 2, core::JudgeId{0xA2}, answers(2)).has_value());
    CHECK(reg.active("intent")->version == 1);
    const Result p = reg.judge("intent", kView, kBudget);
    REQUIRE(p.has_value());
    CHECK(p->value == 1);
    CHECK(p->judge == core::JudgeId{0xA1});  // stamped by the registry, whatever the model claimed
}

TEST_CASE("swapping versions keeps old proposals traceable") {
    ModelRegistry<int> reg;
    REQUIRE(reg.add("intent", 1, core::JudgeId{0xA1}, answers(1)).has_value());
    REQUIRE(reg.add("intent", 2, core::JudgeId{0xA2}, answers(2)).has_value());
    const core::JudgeId before = reg.judge("intent", kView, kBudget)->judge;

    REQUIRE(reg.activate("intent", 2).has_value());
    const Result after = reg.judge("intent", kView, kBudget);
    CHECK(after->value == 2);
    CHECK(after->judge == core::JudgeId{0xA2});

    const auto old = reg.find(before);  // the swapped-out model still resolves
    REQUIRE(old.has_value());
    CHECK(old->name == "intent");
    CHECK(old->version == 1);

    REQUIRE(reg.activate("intent", 1).has_value());  // and can be swapped back
    REQUIRE(reg.swaps().size() == 2);
    CHECK(reg.swaps()[0].from == core::JudgeId{0xA1});
    CHECK(reg.swaps()[0].to == core::JudgeId{0xA2});
    CHECK(reg.swaps()[1].to == core::JudgeId{0xA1});
}

TEST_CASE("names are independent") {
    ModelRegistry<int> reg;
    REQUIRE(reg.add("intent", 1, core::JudgeId{1}, answers(10)).has_value());
    REQUIRE(reg.add("summary", 1, core::JudgeId{2}, answers(20)).has_value());
    CHECK(reg.judge("intent", kView, kBudget)->value == 10);
    CHECK(reg.judge("summary", kView, kBudget)->value == 20);
}

TEST_CASE("bad registrations and unknown models are refused without side effects") {
    ModelRegistry<int> reg;
    REQUIRE(reg.add("intent", 1, core::JudgeId{1}, answers(1)).has_value());
    CHECK(reg.add("other", 1, core::JudgeId{1}, answers(1)).error() == RegistryError::DuplicateId);
    CHECK(reg.add("intent", 1, core::JudgeId{3}, answers(1)).error() == RegistryError::DuplicateVersion);
    CHECK(reg.add("intent", 2, core::JudgeId{4}, ModelRegistry<int>::Fn{}).error() == RegistryError::EmptyJudge);
    CHECK(reg.activate("intent", 7).error() == RegistryError::UnknownModel);
    CHECK(reg.activate("nobody", 1).error() == RegistryError::UnknownModel);
    CHECK_FALSE(reg.active("nobody").has_value());
    CHECK_FALSE(reg.find(core::JudgeId{3}).has_value());
    CHECK(reg.judge("nobody", kView, kBudget).error().code == core::JudgeErrorCode::NoAnswer);
    CHECK(reg.size() == 1);
    CHECK(reg.swaps().empty());

    REQUIRE(reg.activate("intent", 1).has_value());  // re-activating the active version is not a swap
    CHECK(reg.swaps().empty());
}

TEST_CASE("shadow runs every inactive version of a name, stamped with its own id (M5.44a)") {
    ModelRegistry<int> reg;
    REQUIRE(reg.add("intent", 1, core::JudgeId{0xA1}, answers(1)).has_value());
    REQUIRE(reg.add("intent", 2, core::JudgeId{0xA2}, answers(2)).has_value());
    REQUIRE(reg.add("intent", 3, core::JudgeId{0xA3}, answers(3)).has_value());
    REQUIRE(reg.add("other", 1, core::JudgeId{0xB1}, answers(7)).has_value());
    const auto shadows = reg.shadow("intent", kView, kBudget);
    REQUIRE(shadows.size() == 2);
    CHECK(shadows[0].model.version == 2);
    CHECK(shadows[1].model.version == 3);
    REQUIRE(shadows[0].result.has_value());
    CHECK(shadows[0].result->value == 2);
    CHECK(shadows[0].result->judge == core::JudgeId{0xA2});  // the registry's id, not the model's claim
    CHECK(shadows[1].result->judge == core::JudgeId{0xA3});
    // Shadowing changes nothing: the active model and the swap history stay as they were.
    CHECK(reg.active("intent")->version == 1);
    CHECK(reg.swaps().empty());
    CHECK(reg.shadow("unknown", kView, kBudget).empty());
    CHECK(reg.shadow("other", kView, kBudget).empty());  // only one version: nothing to shadow
}

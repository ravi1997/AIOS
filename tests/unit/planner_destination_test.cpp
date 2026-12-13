// M5.32: rules that act on an intent's destination ("move X into Y").

#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "aios/planning/rule_planner.hpp"

using namespace aios;
using core::EpistemicStatus;
using planning::StepTemplate;

namespace {

constexpr core::GoalId kGoal{3};
constexpr core::PrincipalId kUser{1};
constexpr core::Budget kBudget{1'000, 0, 0};

core::Claim intent(std::uint64_t id, std::uint64_t target, const char* verb) {
    core::Claim c{};
    c.id = core::ClaimId{id};
    c.subject = core::ObjectId{target};
    c.predicate = "intent";
    c.object = verb;
    c.status = EpistemicStatus::UserAsserted;
    c.owner = kUser;
    return c;
}

core::Claim destination(std::uint64_t id, std::uint64_t of_intent, std::uint64_t target,
                        EpistemicStatus status = EpistemicStatus::UserAsserted, core::PrincipalId owner = kUser) {
    core::Claim c{};
    c.id = core::ClaimId{id};
    c.subject = core::ObjectId{target};
    c.predicate = "intent.destination";
    c.object = std::to_string(of_intent);
    c.status = status;
    c.owner = owner;
    return c;
}

planning::RulePlanner planner() {
    planning::RuleTable t;
    // Move: read the source, create at the destination, delete the source.
    t.add({"move",
           {StepTemplate{core::Operation::Read, "object.read", {}},
            StepTemplate{.op = core::Operation::Create,
                         .contract = "object.create",
                         .payload = {},
                         .target = StepTemplate::Target::Destination},
            StepTemplate{core::Operation::Delete, "object.delete", {}}}});
    t.add({"read", {StepTemplate{core::Operation::Read, "object.read", {}}}});
    return planning::RulePlanner{core::JudgeId{7}, kGoal, std::move(t)};
}

}  // namespace

TEST_CASE("a destination step acts on the user's destination, and the destination is cited") {
    auto p = planner().judge(core::ContextView({intent(1, 42, "move"), destination(2, 1, 77)}, {}), kBudget);
    REQUIRE(p.has_value());
    REQUIRE(p->value.steps.size() == 3);
    CHECK(p->value.steps[0].effects[0].target == core::ObjectId{42});
    CHECK(p->value.steps[1].effects[0].target == core::ObjectId{77});
    CHECK(p->value.steps[2].effects[0].target == core::ObjectId{42});
    CHECK(p->justification == std::vector<core::ClaimId>{core::ClaimId{1}, core::ClaimId{2}});
}

TEST_CASE("without a valid destination a destination rule does not match, and never falls back to the subject") {
    const auto no_plan = [](std::vector<core::Claim> claims) {
        auto p = planner().judge(core::ContextView(std::move(claims), {}), kBudget);
        REQUIRE_FALSE(p.has_value());
        CHECK(p.error().code == core::JudgeErrorCode::NoAnswer);
    };
    no_plan({intent(1, 42, "move")});
    no_plan({intent(1, 42, "move"), destination(2, 1, 77, EpistemicStatus::ModelInferred)});  // a model's guess
    no_plan({intent(1, 42, "move"), destination(2, 1, 77, EpistemicStatus::Observed)});       // read in a document
    no_plan({intent(1, 42, "move"), destination(2, 1, 77, EpistemicStatus::UserAsserted, core::PrincipalId{2})});
    no_plan({intent(1, 42, "move"), destination(2, 5, 77)});                         // for another intent
    no_plan({intent(1, 42, "move"), destination(2, 1, 77), destination(3, 1, 78)});  // ambiguous
}

TEST_CASE("a destination does not change rules that only act on the subject") {
    auto p = planner().judge(core::ContextView({intent(1, 42, "read"), destination(2, 1, 77)}, {}), kBudget);
    REQUIRE(p.has_value());
    REQUIRE(p->value.steps.size() == 1);
    CHECK(p->value.steps[0].effects[0].target == core::ObjectId{42});
    CHECK(p->justification == std::vector<core::ClaimId>{core::ClaimId{1}});
}

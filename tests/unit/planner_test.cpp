// M4.5: the L0 rule planner and the "ask the user" judge.

#include <string>

#include <doctest/doctest.h>

#include "aios/planning/ask_user.hpp"
#include "aios/planning/rule_planner.hpp"

using namespace aios;
using core::EpistemicStatus;

namespace {

constexpr core::GoalId kGoal{3};

core::Claim intent(std::uint64_t id, std::uint64_t target, const char* verb,
                   EpistemicStatus status = EpistemicStatus::UserAsserted) {
    core::Claim c{};
    c.id = core::ClaimId{id};
    c.subject = core::ObjectId{target};
    c.predicate = "intent";
    c.object = verb;
    c.status = status;
    c.owner = core::PrincipalId{1};
    return c;
}

planning::RuleTable rules(core::ContentStore& content) {
    planning::RuleTable t;
    t.add({"archive",
           {{core::Operation::Read, "object.read", {}},
            {core::Operation::Write, "object.write", content.put("[archived]")}}});
    t.add({"delete", {{core::Operation::Delete, "object.delete", {}}}});
    return t;
}

constexpr core::Budget kBudget{1'000, 0, 0};

}  // namespace

static_assert(core::Judge<planning::RulePlanner>);
static_assert(core::Judge<planning::AskUserJudge>);

TEST_CASE("a matching rule becomes a sequential plan over the intent's target") {
    core::ContentStore content;
    planning::RulePlanner planner{core::JudgeId{7}, kGoal, rules(content)};
    auto p = planner.judge(core::ContextView({intent(1, 42, "archive")}, {}), kBudget);
    REQUIRE(p.has_value());
    const core::Plan& plan = p->value;
    CHECK(plan.goal == kGoal);
    REQUIRE(plan.steps.size() == 2);
    CHECK(plan.steps[0].effects[0].op == core::Operation::Read);
    CHECK(plan.steps[1].effects[0].payload == core::ContentRef::of("[archived]"));
    CHECK(plan.steps[1].effects[0].target == core::ObjectId{42});
    CHECK(plan.edges == std::vector<core::PlanEdge>{{0, 1}});
    CHECK(core::topological_order(plan).has_value());
    CHECK(p->justification == std::vector<core::ClaimId>{core::ClaimId{1}});
    CHECK(p->judge == core::JudgeId{7});
    CHECK_FALSE(p->confidence.has_value());  // a rule has no confidence to offer
}

TEST_CASE("the planner is deterministic") {
    core::ContentStore content;
    planning::RulePlanner a{core::JudgeId{7}, kGoal, rules(content)};
    planning::RulePlanner b{core::JudgeId{7}, kGoal, rules(content)};
    const core::ContextView view({intent(1, 42, "archive"), intent(2, 43, "delete")}, {});
    auto pa = a.judge(view, kBudget);
    auto pb = b.judge(view, kBudget);
    REQUIRE(pa.has_value());
    REQUIRE(pb.has_value());
    REQUIRE(pa->value.steps.size() == pb->value.steps.size());
    for (std::size_t i = 0; i < pa->value.steps.size(); ++i) {
        CHECK(pa->value.steps[i].id == pb->value.steps[i].id);
        CHECK(pa->value.steps[i].effects[0].op == pb->value.steps[i].effects[0].op);
    }
}

TEST_CASE("only user-asserted intents are planned; a document cannot inject one") {
    core::ContentStore content;
    planning::RulePlanner planner{core::JudgeId{7}, kGoal, rules(content)};
    auto injected = intent(1, 42, "delete", EpistemicStatus::Observed);
    injected.label = core::kUntrusted;
    auto p = planner.judge(core::ContextView({injected}, {}), kBudget);
    REQUIRE_FALSE(p.has_value());
    CHECK(p.error().code == core::JudgeErrorCode::NoAnswer);
}

TEST_CASE("an intent with no rule is no answer, and the ask-user judge turns it into a question") {
    core::ContentStore content;
    planning::RulePlanner planner{core::JudgeId{7}, kGoal, rules(content)};
    const core::ContextView view({intent(1, 42, "summarise")}, {});
    auto p = planner.judge(view, kBudget);
    REQUIRE_FALSE(p.has_value());
    CHECK(p.error().code == core::JudgeErrorCode::NoAnswer);

    planning::AskUserJudge ask{core::JudgeId{8}};
    auto q = ask.judge(view, kBudget);
    REQUIRE(q.has_value());
    CHECK(q->value.about == std::vector<core::ClaimId>{core::ClaimId{1}});
    CHECK(q->value.text.find("summarise") != std::string::npos);
}

TEST_CASE("plan_or_ask always yields a plan or a question") {
    core::ContentStore content;
    planning::RulePlanner planner{core::JudgeId{7}, kGoal, rules(content)};
    planning::AskUserJudge ask{core::JudgeId{8}};
    auto planned = planning::plan_or_ask(planner, ask, core::ContextView({intent(1, 42, "archive")}, {}), kBudget);
    CHECK(std::holds_alternative<core::Proposal<core::Plan>>(planned));
    auto asked = planning::plan_or_ask(planner, ask, core::ContextView({intent(1, 42, "fly")}, {}), kBudget);
    CHECK(std::holds_alternative<core::Proposal<planning::Question>>(asked));
    auto empty = planning::plan_or_ask(planner, ask, core::ContextView({}, {}), kBudget);
    CHECK(std::holds_alternative<core::Proposal<planning::Question>>(empty));
}

TEST_CASE("judges refuse when the budget cannot cover them") {
    core::ContentStore content;
    planning::RulePlanner planner{core::JudgeId{7}, kGoal, rules(content)};
    auto p = planner.judge(core::ContextView({intent(1, 42, "archive")}, {}), core::Budget{0, 0, 0});
    REQUIRE_FALSE(p.has_value());
    CHECK(p.error().code == core::JudgeErrorCode::OverBudget);
}

TEST_CASE("the question names every intent and cites them as evidence") {
    planning::AskUserJudge ask{core::JudgeId{8}};
    auto q = ask.judge(core::ContextView({intent(1, 42, "fly"), intent(2, 43, "archive")}, {}), kBudget);
    REQUIRE(q.has_value());
    CHECK(q->value.text.find("fly") != std::string::npos);
    CHECK(q->value.text.find("archive") != std::string::npos);
    CHECK(q->justification == std::vector<core::ClaimId>{core::ClaimId{1}, core::ClaimId{2}});
}

TEST_CASE("a rule whose verb cannot name a Step is refused, not truncated") {
    const std::string verb(core::StepName::kMaxSize + 1, 'v');
    planning::RuleTable t;
    t.add({verb, {{core::Operation::Read, "object.read", {}}}});
    planning::RulePlanner planner{core::JudgeId{7}, kGoal, std::move(t)};
    auto p = planner.judge(core::ContextView({intent(1, 42, verb.c_str())}, {}), kBudget);
    REQUIRE_FALSE(p.has_value());
    CHECK(p.error().code == core::JudgeErrorCode::Internal);
}

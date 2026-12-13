#include "aios/sim/goal_context.hpp"

#include <cstdint>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/planning/ask_user.hpp"
#include "aios/planning/rule_planner.hpp"

using namespace aios;

namespace {

constexpr core::PrincipalId kUser{1};
constexpr core::ObjectId kSpace{100};
constexpr core::ObjectId kTarget{1};
constexpr core::Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

planning::RuleTable rules(sim::ObjectStore& store) {
    planning::RuleTable t;
    t.add({"archive",
           {{core::Operation::Read, "object.read", {}},
            {core::Operation::Write, "object.write", store.content().put("[archived]")}}});
    return t;
}

struct Harness {
    core::ContractRegistry contracts = [] {
        core::ContractRegistry r = core::ContractRegistry::builtin();
        REQUIRE(services::KnowledgeService::register_contracts(r));
        REQUIRE(services::MemoryService::register_contracts(r));
        REQUIRE(services::ContextService::register_contracts(r));
        return r;
    }();
    core::CapTable table;
    core::AuditLog audit;
    core::Governor gov{core::Policy{}, contracts, table, audit};
    services::KnowledgeService knowledge{gov, table};
    services::MemoryService memory{audit, gov, table, test::kMemorySecret};
    services::ContextService context{knowledge, memory};
    sim::ObjectStore store;
    sim::Outbox outbox;
    sim::Executor executor{store, outbox, gov};
    planning::RulePlanner planner{core::JudgeId{1}, core::GoalId{1}, rules(store)};
    planning::AskUserJudge ask{core::JudgeId{2}};
    core::CapSet space_caps;

    Harness() {
        REQUIRE(memory.open_space(kSpace, kUser));
        space_caps.add(*table.mint_root(kUser, kSpace, core::Rights::Read | core::Rights::Create));
        store.put(kTarget, "content");
        core::Claim c{};
        c.id = core::ClaimId{1};
        c.subject = kTarget;
        c.predicate = "intent";
        c.object = "archive";
        c.status = core::EpistemicStatus::UserAsserted;
        c.owner = kUser;
        const core::Effect e{core::Operation::Create,
                             kSpace,
                             core::ContentRef::of(services::MemoryService::payload_for(c.id)),
                             core::Reversibility::Reversible,
                             core::kTrusted,
                             "memory.record"};
        auto auth = gov.authorize(
            core::Proposal<core::StepSpec>{core::StepSpec{core::StepId{90}, "record", {e}, core::Budget{1, 0, 0}},
                                           {},
                                           {},
                                           core::kTrusted,
                                           {},
                                           core::JudgeId{1}},
            space_caps, kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "intent").has_value());
    }

    core::ViewId view(core::GoalId goal, core::StepId step) {
        services::ContextQuery q;
        q.memory_spaces = {kSpace};
        q.budget = kPlenty;
        auto id = context.assemble(space_caps, goal, step, q);
        REQUIRE(id.has_value());
        return *id;
    }

    core::CapSet target(core::Rights r) {
        core::CapSet s;
        s.add(*table.mint_root(kUser, kTarget, r));
        return s;
    }
};

}  // namespace

TEST_CASE("a goal that completes releases every view it assembled, and only those") {
    Harness h;
    const auto first = h.view(core::GoalId{1}, core::StepId{1});
    const auto second = h.view(core::GoalId{1}, core::StepId{2});
    const auto other = h.view(core::GoalId{2}, core::StepId{3});
    core::Goal goal{core::GoalId{1}, kUser};

    const auto result =
        sim::run_goal_in_context(goal, h.planner, h.ask, h.context, first, h.gov, h.executor,
                                 h.target(core::Rights::Read | core::Rights::Write), core::Budget{1'000'000, 0, 0});
    CHECK(result.outcome == sim::Outcome::Completed);
    CHECK(h.context.view(first) == nullptr);
    CHECK(h.context.view(second) == nullptr);
    CHECK(h.context.view(other) != nullptr);
    CHECK(h.context.live_views() == 1);
}

TEST_CASE("a goal that asks the user keeps its views, so it can resume") {
    Harness h;
    const auto first = h.view(core::GoalId{1}, core::StepId{1});
    core::Goal goal{core::GoalId{1}, kUser};
    const auto result = sim::run_goal_in_context(goal, h.planner, h.ask, h.context, first, h.gov, h.executor,
                                                 h.target(core::Rights::Read), core::Budget{1'000'000, 0, 0});
    CHECK(result.outcome == sim::Outcome::AskedUser);
    CHECK(h.context.view(first) != nullptr);

    // Cancelling it ends it, and its views go with it.
    REQUIRE(goal.apply(core::GoalEvent::Cancel));
    CHECK(sim::release_if_ended(h.context, goal) == 1);
    CHECK(h.context.view(first) == nullptr);
    CHECK(sim::release_if_ended(h.context, goal) == 0);
}

TEST_CASE("a released view is never judged") {
    Harness h;
    const auto first = h.view(core::GoalId{1}, core::StepId{1});
    REQUIRE(h.context.release(first));
    core::Goal goal{core::GoalId{1}, kUser};
    const auto result =
        sim::run_goal_in_context(goal, h.planner, h.ask, h.context, first, h.gov, h.executor,
                                 h.target(core::Rights::Read | core::Rights::Write), core::Budget{1'000'000, 0, 0});
    CHECK(result.outcome == sim::Outcome::AskedUser);
    CHECK(goal.state() == core::GoalState::Received);
    CHECK(h.store.get(kTarget) == "content");
}

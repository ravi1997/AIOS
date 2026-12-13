// M4.4: interruption and resume. Committed Steps are skipped, execution re-enters through
// Authorized, and an External effect that was sent but not acknowledged is never retried
// automatically.

#include <vector>

#include <doctest/doctest.h>

#include "aios/core/goal.hpp"
#include "aios/core/governor.hpp"

using namespace aios::core;

namespace {

constexpr GoalId kGoal{1};
constexpr PrincipalId kUser{1};

StepSpec step(std::uint64_t id, Operation op = Operation::Read, const char* contract = "object.read") {
    return StepSpec{StepId{id},
                    "s",
                    {Effect{op, ObjectId{1}, ContentRef::of("p"), Reversibility::Pure, kTrusted, contract}},
                    Budget{}};
}

struct Harness {
    AuditLog log;
    ContractRegistry contracts = ContractRegistry::builtin();
    CapTable table;
    Governor gov{Policy{}, contracts, table, log};
    Plan plan{kGoal, {step(1), step(2), step(3)}, {{0, 1}, {1, 2}}};

    Authorized<Plan> authorized() {
        CapSet held;
        held.add(*table.mint_root(kUser, ObjectId{1}, Rights::Read));
        return *gov.authorize(Proposal<Plan>{plan, {}, {}, kTrusted, {}, JudgeId{1}}, held, Budget{1'000'000, 0, 0});
    }

    Goal executing() {
        Goal g{kGoal, kUser};
        REQUIRE(g.apply(GoalEvent::Plan));
        REQUIRE(g.authorize(authorized()));
        REQUIRE(g.apply(GoalEvent::Start));
        return g;
    }
};

}  // namespace

TEST_CASE("committed Steps are checkpointed and skipped on resume") {
    Harness h;
    Goal g = h.executing();
    CHECK(remaining_steps(h.plan, g) == std::vector<std::size_t>{0, 1, 2});
    REQUIRE(g.record_commit(StepId{1}));
    CHECK(g.committed(StepId{1}));
    CHECK(remaining_steps(h.plan, g) == std::vector<std::size_t>{1, 2});

    REQUIRE(g.apply(GoalEvent::Pause));
    REQUIRE(g.apply(GoalEvent::Resume));
    CHECK(g.state() == GoalState::Authorized);  // the Governor's checks come first again
    CHECK(remaining_steps(h.plan, g) == std::vector<std::size_t>{1, 2});
}

TEST_CASE("commits are recorded only while Executing") {
    Harness h;
    Goal g{kGoal, kUser};
    CHECK_FALSE(g.record_commit(StepId{1}));
    g = h.executing();
    REQUIRE(g.apply(GoalEvent::Pause));
    CHECK_FALSE(g.record_commit(StepId{1}));
}

TEST_CASE("an External effect can be recorded only for a checkpointed Step") {
    Harness h;
    Goal g = h.executing();
    // Outbound effects leave only after the local commit, so the Step is never re-run.
    CHECK_FALSE(g.record_external_sent(StepId{2}, 0));
    REQUIRE(g.record_commit(StepId{2}));
    CHECK(g.record_external_sent(StepId{2}, 0));
    CHECK_FALSE(g.record_external_sent(StepId{2}, 0));  // already outstanding
}

TEST_CASE("an unacknowledged External effect sends the Goal to AwaitingApproval on resume") {
    Harness h;
    Goal g = h.executing();
    REQUIRE(g.record_commit(StepId{2}));
    REQUIRE(g.record_external_sent(StepId{2}, 0));
    CHECK(g.unacknowledged() == std::vector<OutboundRef>{{StepId{2}, 0}});

    REQUIRE(g.apply(GoalEvent::Pause));
    REQUIRE(g.apply(GoalEvent::Resume));
    CHECK(g.state() == GoalState::AwaitingApproval);  // never retried automatically
    CHECK_FALSE(g.authorization().has_value());
    CHECK_FALSE(g.apply(GoalEvent::Start));
    // No authorisation, even a fresh one (say via a standing grant), until the effect is resolved.
    CHECK_FALSE(g.authorize(h.authorized()));
    REQUIRE(g.acknowledge(StepId{2}, 0));
    CHECK(g.authorize(h.authorized()));
    CHECK(remaining_steps(h.plan, g) == std::vector<std::size_t>{0, 2});  // Step 2 is not sent again
}

TEST_CASE("each outbound effect of a Step is tracked on its own") {
    Harness h;
    Goal g = h.executing();
    REQUIRE(g.record_commit(StepId{2}));
    REQUIRE(g.record_external_sent(StepId{2}, 0));
    REQUIRE(g.record_external_sent(StepId{2}, 1));
    CHECK(g.acknowledge(StepId{2}, 0));
    CHECK(g.unacknowledged() == std::vector<OutboundRef>{{StepId{2}, 1}});
    REQUIRE(g.apply(GoalEvent::Pause));
    REQUIRE(g.apply(GoalEvent::Resume));
    CHECK(g.state() == GoalState::AwaitingApproval);
}

TEST_CASE("an acknowledged External effect resumes normally") {
    Harness h;
    Goal g = h.executing();
    REQUIRE(g.record_commit(StepId{2}));
    REQUIRE(g.record_external_sent(StepId{2}, 0));
    CHECK(g.acknowledge(StepId{2}, 0));
    CHECK_FALSE(g.acknowledge(StepId{2}, 0));
    CHECK(g.unacknowledged().empty());
    REQUIRE(g.apply(GoalEvent::Pause));
    REQUIRE(g.apply(GoalEvent::Resume));
    CHECK(g.state() == GoalState::Authorized);
}

TEST_CASE("replanning clears the checkpoint but not the uncertainty") {
    Harness h;
    Goal g = h.executing();
    REQUIRE(g.record_commit(StepId{1}));
    REQUIRE(g.record_external_sent(StepId{1}, 0));
    REQUIRE(g.apply(GoalEvent::Replan));
    CHECK_FALSE(g.committed(StepId{1}));    // the new plan is checked whole
    CHECK(g.unacknowledged().size() == 1);  // the world may still have changed
    REQUIRE(g.apply(GoalEvent::Plan));
    CHECK_FALSE(g.authorize(h.authorized()));  // still blocked until resolved
}

TEST_CASE("the checkpoint belongs to the plan it was made under") {
    Harness h;
    Goal g = h.executing();
    REQUIRE(g.record_commit(StepId{1}));
    REQUIRE(g.record_commit(StepId{2}));
    REQUIRE(g.record_external_sent(StepId{2}, 0));
    REQUIRE(g.apply(GoalEvent::Pause));
    REQUIRE(g.apply(GoalEvent::Resume));
    REQUIRE(g.state() == GoalState::AwaitingApproval);
    REQUIRE(g.acknowledge(StepId{2}, 0));

    // The same plan keeps its checkpoint.
    Goal same = h.executing();
    REQUIRE(same.record_commit(StepId{1}));
    REQUIRE(same.apply(GoalEvent::Pause));
    REQUIRE(same.apply(GoalEvent::Resume));
    CHECK(same.committed(StepId{1}));

    // A different plan that reuses Step id 1 for other work starts with an empty checkpoint.
    h.plan.steps[0].effects[0].payload = ContentRef::of("different work");
    REQUIRE(g.authorize(h.authorized()));
    CHECK_FALSE(g.committed(StepId{1}));
    CHECK(remaining_steps(h.plan, g) == std::vector<std::size_t>{0, 1, 2});
}

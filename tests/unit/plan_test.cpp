// M4.3: a Plan is a DAG of StepSpecs, and the Governor checks a whole Plan before it runs.

#include "aios/core/plan.hpp"

#include <utility>

#include <doctest/doctest.h>

#include "aios/core/goal.hpp"
#include "aios/core/governor.hpp"

using namespace aios::core;

namespace {

constexpr PrincipalId kUser{1};
constexpr ObjectId kDoc{1};
constexpr GoalId kGoal{9};

StepSpec step(std::uint64_t id, Operation op, const char* contract, Budget b = Budget{}) {
    return StepSpec{
        StepId{id}, "s", {Effect{op, kDoc, ContentRef::of("p"), Reversibility::Pure, kTrusted, contract}}, b};
}

Proposal<Plan> propose(Plan plan) {
    return Proposal<Plan>{std::move(plan), {}, {}, kTrusted, {}, JudgeId{1}};
}

struct Harness {
    AuditLog log;
    ContractRegistry contracts = ContractRegistry::builtin();
    CapTable table;
    Governor gov{Policy{}, contracts, table, log};

    CapSet caps(Rights r) {
        CapSet set;
        set.add(*table.mint_root(kUser, kDoc, r));
        return set;
    }
};

constexpr Budget kPlenty{1'000'000, 0, 0};

}  // namespace

TEST_CASE("topological order is deterministic, lowest index first") {
    Plan p{kGoal,
           {step(1, Operation::Read, "object.read"), step(2, Operation::Read, "object.read"),
            step(3, Operation::Read, "object.read")},
           {{2, 0}}};
    const auto order = topological_order(p);
    REQUIRE(order.has_value());
    CHECK(*order == std::vector<std::size_t>{1, 2, 0});
}

TEST_CASE("malformed plans have no order") {
    const auto r = step(1, Operation::Read, "object.read");
    CHECK_FALSE(topological_order(Plan{kGoal, {r, step(2, Operation::Read, "object.read")}, {{0, 1}, {1, 0}}}));
    CHECK_FALSE(topological_order(Plan{kGoal, {r}, {{0, 0}}}));  // self loop
    CHECK_FALSE(topological_order(Plan{kGoal, {r}, {{0, 1}}}));  // missing step
    CHECK_FALSE(topological_order(Plan{kGoal, {r, r}, {}}));     // duplicate step id
    CHECK(topological_order(Plan{kGoal, {}, {}}).has_value());   // an empty plan is fine
}

TEST_CASE("well_formed agrees with topological_order and needs no heap (M1.5c2c3)") {
    const auto r = step(1, Operation::Read, "object.read");
    const auto r2 = step(2, Operation::Read, "object.read");
    CHECK_FALSE(well_formed(Plan{kGoal, {r, r2}, {{0, 1}, {1, 0}}}));  // cycle
    CHECK_FALSE(well_formed(Plan{kGoal, {r}, {{0, 0}}}));              // self loop
    CHECK_FALSE(well_formed(Plan{kGoal, {r}, {{0, 1}}}));              // missing step
    CHECK_FALSE(well_formed(Plan{kGoal, {r, r}, {}}));                 // duplicate step id
    CHECK(well_formed(Plan{kGoal, {}, {}}));
    CHECK(well_formed(Plan{kGoal, {r, r2}, {{1, 0}, {1, 0}}}));  // a repeated edge is harmless
    static_assert(noexcept(well_formed(std::declval<const Plan&>())));
}

TEST_CASE("a Plan of more than kMaxPlanSteps Steps is malformed, and the Governor denies it") {
    Plan chain{kGoal, {}, {}};
    for (std::uint64_t i = 0; i < kMaxPlanSteps; ++i) {
        chain.steps.push_back(step(i + 1, Operation::Read, "object.read"));
        if (i > 0) {
            chain.edges.push_back(PlanEdge{i - 1, i});
        }
    }
    CHECK(well_formed(chain));
    chain.steps.push_back(step(kMaxPlanSteps + 1, Operation::Read, "object.read"));
    CHECK_FALSE(well_formed(chain));
    CHECK(topological_order(chain).has_value());  // ordering is still defined; authorising is not

    Harness h;
    const auto a = h.gov.authorize(propose(chain), h.caps(Rights::Read), kPlenty);
    REQUIRE_FALSE(a.has_value());
    CHECK(a.error().reason == DenialReason::MalformedPlan);
    CHECK(h.log.entries().back().reason == DenialReason::MalformedPlan);
}

TEST_CASE("an authorised plan records one audit entry per effect, tagged with its Step") {
    Harness h;
    const Plan plan{
        kGoal, {step(1, Operation::Read, "object.read"), step(2, Operation::Write, "object.write")}, {{0, 1}}};
    auto a = h.gov.authorize(propose(plan), h.caps(Rights::Read | Rights::Write), kPlenty);
    REQUIRE(a.has_value());
    REQUIRE(h.log.entries().size() == 2);
    CHECK(h.log.entries()[0].step == StepId{1});
    CHECK(h.log.entries()[1].step == StepId{2});
    CHECK(h.log.entries()[0].goal == kGoal);  // every record names the owning Goal
    CHECK(h.log.entries()[1].goal == kGoal);
    CHECK(a->value().steps.size() == 2);

    Goal g{kGoal, kUser};
    REQUIRE(g.apply(GoalEvent::Plan));
    CHECK(g.authorize(*a));
    CHECK(g.state() == GoalState::Authorized);
}

TEST_CASE("one Step without authority denies the whole plan") {
    Harness h;
    const Plan plan{kGoal, {step(1, Operation::Read, "object.read"), step(2, Operation::Delete, "object.delete")}, {}};
    auto a = h.gov.authorize(propose(plan), h.caps(Rights::Read), kPlenty);
    REQUIRE_FALSE(a.has_value());
    CHECK(a.error().reason == DenialReason::MissingCapability);
}

TEST_CASE("a cyclic plan is denied and the denial is audited") {
    Harness h;
    const Plan plan{
        kGoal, {step(1, Operation::Read, "object.read"), step(2, Operation::Read, "object.read")}, {{0, 1}, {1, 0}}};
    auto a = h.gov.authorize(propose(plan), h.caps(Rights::Read), kPlenty);
    REQUIRE_FALSE(a.has_value());
    CHECK(a.error().reason == DenialReason::MalformedPlan);
    REQUIRE_FALSE(h.log.entries().empty());
    CHECK(h.log.entries().back().verdict == Verdict::Denied);
    CHECK(h.log.entries().back().reason == DenialReason::MalformedPlan);
}

TEST_CASE("the budget check covers the sum of every Step, not each one alone") {
    Harness h;
    // Each Step fits on its own (its budget plus object.read's 1000 cost bound), the pair does not.
    const Plan plan{kGoal,
                    {step(1, Operation::Read, "object.read", Budget{400, 0, 0}),
                     step(2, Operation::Read, "object.read", Budget{400, 0, 0})},
                    {}};
    auto a = h.gov.authorize(propose(plan), h.caps(Rights::Read), Budget{2'000, 0, 0});
    REQUIRE_FALSE(a.has_value());
    CHECK(a.error().reason == DenialReason::OverBudget);
}

TEST_CASE("the worst Step decides approval, and a plan approval names the Goal") {
    Harness h;
    const Plan plan{kGoal, {step(1, Operation::Read, "object.read"), step(2, Operation::Send, "mail.send")}, {}};
    const auto held = h.caps(Rights::Read | Rights::Send);
    auto unapproved = h.gov.authorize(propose(plan), held, kPlenty);
    REQUIRE_FALSE(unapproved.has_value());
    CHECK(unapproved.error().reason == DenialReason::NeedsApproval);

    // A Step-level approval does not approve a plan.
    CHECK_FALSE(h.gov.authorize(propose(plan), held, kPlenty, UserApproval{StepId{2}, kUser}).has_value());
    CHECK_FALSE(h.gov.authorize(propose(plan), held, kPlenty, UserApproval{StepId{}, kUser, GoalId{8}}).has_value());
    auto approved = h.gov.authorize(propose(plan), held, kPlenty, UserApproval{StepId{}, kUser, kGoal});
    REQUIRE(approved.has_value());
    CHECK(h.log.entries().back().verdict == Verdict::Approved);
    CHECK(h.log.entries().back().approved_by == kUser);
}

TEST_CASE("a Goal accepts only its own plan's authorisation") {
    Harness h;
    const Plan other{GoalId{8}, {step(1, Operation::Read, "object.read")}, {}};
    auto a = h.gov.authorize(propose(other), h.caps(Rights::Read), kPlenty);
    REQUIRE(a.has_value());
    Goal g{kGoal, kUser};
    REQUIRE(g.apply(GoalEvent::Plan));
    CHECK_FALSE(g.authorize(*a));
    CHECK(g.state() == GoalState::Planned);
}

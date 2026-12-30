// M1.9: Governor::check, a whole-Plan preflight. It applies the authority rules (5, 1, 6 and
// well-formedness) through the same path as authorisation, skips the approval rules, audits a
// pass as Prechecked, and returns nothing that could be executed.

#include <concepts>
#include <type_traits>
#include <utility>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/core/plan.hpp"

using namespace aios::core;

namespace {

constexpr PrincipalId kUser{1};
constexpr ObjectId kDoc{1};
constexpr GoalId kGoal{9};
constexpr Budget kPlenty{1'000'000, 0, 0};

StepSpec step(std::uint64_t id, Operation op, const char* contract, Budget b = Budget{}) {
    return StepSpec{
        StepId{id}, "s", {Effect{op, kDoc, ContentRef::of("p"), Reversibility::Reversible, kTrusted, contract}}, b};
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

Plan read_then_write() {
    return Plan{kGoal, {step(1, Operation::Read, "object.read"), step(2, Operation::Write, "object.write")}, {{0, 1}}};
}

}  // namespace

// check() hands back no authority: nothing it returns converts into an Authorized value.
using CheckResult = decltype(std::declval<Governor&>().check(
    std::declval<const Proposal<Plan>&>(), std::declval<const CapSet&>(), std::declval<const Budget&>()));
static_assert(std::same_as<CheckResult, std::expected<void, Denial>>);
static_assert(!std::is_convertible_v<CheckResult, Authorized<Plan>>);
static_assert(!std::is_convertible_v<CheckResult, Authorized<StepSpec>>);
static_assert(!std::is_constructible_v<Authorized<Plan>, CheckResult>);

TEST_CASE("a Plan that passes the preflight is audited as Prechecked, one record per effect") {
    Harness h;
    const auto r = h.gov.check(propose(read_then_write()), h.caps(Rights::Read | Rights::Write), kPlenty);
    REQUIRE(r.has_value());
    REQUIRE(h.log.entries().size() == 2);
    for (const auto& e : h.log.entries()) {
        CHECK(e.verdict == Verdict::Prechecked);
        CHECK(e.reason == DenialReason::None);
        CHECK(e.goal == kGoal);
        CHECK_FALSE(e.approved_by.has_value());
    }
    CHECK(h.log.entries()[0].step == StepId{1});
    CHECK(h.log.entries()[1].step == StepId{2});
    CHECK(h.log.verify());
}

TEST_CASE("the preflight skips the approval rules: an External Step passes it but authorize still asks") {
    Harness h;
    CapSet caps;
    caps.add(*h.table.mint_root(kUser, kDoc, Rights::Send));
    const auto plan = propose(Plan{kGoal, {step(1, Operation::Send, "mail.send")}, {}});
    REQUIRE(h.gov.check(plan, caps, kPlenty).has_value());
    CHECK(h.log.entries().back().verdict == Verdict::Prechecked);

    const auto auth = h.gov.authorize(plan, caps, kPlenty);
    REQUIRE_FALSE(auth.has_value());
    CHECK(auth.error().reason == DenialReason::NeedsApproval);
}

TEST_CASE("every preflight denial is audited as Denied with its reason") {
    SUBCASE("rule 5: unknown contract") {
        Harness h;
        const auto r = h.gov.check(propose(Plan{kGoal, {step(1, Operation::Read, "no.such.op")}, {}}),
                                   h.caps(Rights::Read), kPlenty);
        REQUIRE_FALSE(r.has_value());
        CHECK(r.error().reason == DenialReason::UnknownContract);
        REQUIRE(h.log.entries().size() == 1);
        CHECK(h.log.entries()[0].verdict == Verdict::Denied);
        CHECK(h.log.entries()[0].reason == DenialReason::UnknownContract);
    }
    SUBCASE("rule 1: missing capability") {
        Harness h;
        const auto r = h.gov.check(propose(read_then_write()), h.caps(Rights::Read), kPlenty);
        REQUIRE_FALSE(r.has_value());
        CHECK(r.error().reason == DenialReason::MissingCapability);
        REQUIRE(h.log.entries().size() == 2);
        CHECK(h.log.entries()[1].verdict == Verdict::Denied);
        CHECK(h.log.entries()[1].reason == DenialReason::MissingCapability);
    }
    SUBCASE("rule 6: over budget") {
        Harness h;
        const auto r =
            h.gov.check(propose(Plan{kGoal, {step(1, Operation::Read, "object.read", Budget{10, 0, 0})}, {}}),
                        h.caps(Rights::Read), Budget{1, 0, 0});
        REQUIRE_FALSE(r.has_value());
        CHECK(r.error().reason == DenialReason::OverBudget);
        REQUIRE(h.log.entries().size() == 1);
        CHECK(h.log.entries()[0].reason == DenialReason::OverBudget);
    }
    SUBCASE("a malformed Plan") {
        Harness h;
        const auto s = step(1, Operation::Read, "object.read");
        const auto r = h.gov.check(propose(Plan{kGoal, {s, s}, {}}), h.caps(Rights::Read), kPlenty);
        REQUIRE_FALSE(r.has_value());
        CHECK(r.error().reason == DenialReason::MalformedPlan);
        REQUIRE(h.log.entries().size() == 2);
        CHECK(h.log.entries()[0].verdict == Verdict::Denied);
        CHECK(h.log.entries()[0].reason == DenialReason::MalformedPlan);
    }
}

#include "aios/sim/close_tree_runner.hpp"

#include <span>
#include <vector>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"

using namespace aios::core;
using namespace aios::services;
using aios::sim::CloseTreeRunner;
using RunError = CloseTreeRunner::RunError;

namespace {

constexpr ObjectId kParent{7};
constexpr ObjectId kRoot{70};
constexpr ObjectId kA{72};
constexpr ObjectId kB{73};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};
constexpr GoalId kGoal{5};
constexpr StepId kFirst{40};

Claim claim(std::uint64_t id, std::vector<ClaimId> evidence = {}) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{100 + id};
    c.predicate = "colour";
    c.object = "red";
    c.recorded_at = 10;
    c.status = EpistemicStatus::Observed;
    c.provenance.evidence_claims = std::move(evidence);
    return c;
}

/// A sink that can start failing, to exhaust the audit log.
struct SwitchSink final : AuditSink {
    bool ok{true};
    [[nodiscard]] bool write(std::span<const AuditRecord> /*records*/) noexcept override { return ok; }
};

/// kRoot with children kA and kB; `caps` holds every scope's root.
struct Tree {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(KnowledgeService::register_contracts(r));
        return r;
    }();
    CapTable table;
    SwitchSink sink;
    AuditLog audit{sink};
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};
    CapSet caps;

    Tree() {
        CapSet parent;
        parent.add(*table.mint_root(kUser, kParent, Rights::Create));
        create(kRoot, parent, kParent);
        create(kA, caps, kRoot);
        create(kB, caps, kRoot);
    }

    void create(ObjectId scope, const CapSet& with, ObjectId under) {
        const StepSpec spec{StepId{1},
                            StepName{"create"},
                            {Effect{Operation::Create, under, ContentRef::of(KnowledgeService::scope_payload(scope)),
                                    Reversibility::Reversible, kTrusted, "knowledge.create_scope"}},
                            Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, with, kPlenty);
        REQUIRE(auth.has_value());
        auto cap = knowledge.create_scope(*auth, table, scope);
        REQUIRE(cap.has_value());
        caps.add(*cap);
    }

    void know(const Claim& c, ObjectId scope) {
        const StepSpec spec{StepId{2},
                            StepName{"assert"},
                            {Effect{Operation::Create, scope, ContentRef::of(KnowledgeService::payload_for(c.id)),
                                    Reversibility::Reversible, kTrusted, "knowledge.assert"}},
                            Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, caps, kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(knowledge.assert_claim(*auth, c).has_value());
    }

    CloseTreeRunner runner() { return CloseTreeRunner{gov, contracts, knowledge, table, {caps, ClaimId{900}}}; }
};

}  // namespace

TEST_CASE("the runner closes a scope tree one approved Step at a time, children first") {
    Tree t;
    t.know(claim(1), kRoot);
    t.know(claim(2), kA);
    t.know(claim(3), kB);
    CloseTreeRunner run = t.runner();
    CHECK(run.approve(UserApproval{kFirst, kUser}, 20).error() == RunError::NothingToRun);
    REQUIRE(run.start(kRoot, kGoal, kFirst).has_value());
    CHECK(run.pending_scopes() == std::vector{kA, kB, kRoot});
    CHECK(run.next_scope() == kA);

    // An approval for another Step is denied and changes nothing; the right one goes through.
    CHECK(run.approve(UserApproval{StepId{kFirst.v + 1}, kUser}, 20).error() == RunError::Denied);
    CHECK(run.next_step() == kFirst);
    for (std::uint64_t i = 0; i < 3; ++i) {
        const auto step = run.next_step();
        REQUIRE(step.has_value());
        CHECK(*step == StepId{kFirst.v + i});
        const std::size_t audited = t.audit.entries().size();
        REQUIRE(run.approve(UserApproval{*step, kUser}, 20).has_value());
        const AuditRecord& close = t.audit.entries()[audited];
        CHECK(close.contract.view() == "knowledge.close_scope");
        CHECK(close.verdict == Verdict::Approved);
        CHECK(close.approved_by == std::optional<PrincipalId>{kUser});
    }
    CHECK(run.done());
    CHECK(run.pending_scopes().empty());
    CHECK_FALSE(run.next_step().has_value());
    CHECK(t.knowledge.close_tree_plan(t.caps, kRoot, kGoal, kFirst).error().code == KnowledgeError::Code::ScopeClosed);
    // Closing revoked the scopes' roots; a fresh reader still sees what closing removed.
    CapSet reader;
    reader.add(*t.table.mint_root(kUser, kB, Rights::Read));
    const auto gone = t.knowledge.retractions(reader, kB, 0);
    REQUIRE(gone.has_value());
    REQUIRE(gone->size() == 1);
    CHECK(gone->front().note.retraction == ClaimId{901});
    CHECK(gone->front().note.reason == RetractionReason::scope_closed());
}

TEST_CASE("the runner stops at the first refused Step and reports what stayed open") {
    Tree t;
    t.know(claim(2), kA);
    CloseTreeRunner run = t.runner();
    REQUIRE(run.start(kRoot, kGoal, kFirst).has_value());
    // After planning, a Claim in the root starts citing kA's Claim: closing kA is now refused.
    t.know(claim(1, {ClaimId{2}}), kRoot);
    CHECK(run.approve(UserApproval{kFirst, kUser}, 20).error() == RunError::Refused);
    REQUIRE(run.refusal().has_value());
    CHECK(run.refusal()->code == KnowledgeError::Code::DependentsLive);
    CHECK(run.pending_scopes() == std::vector{kA, kB, kRoot});
    CHECK_FALSE(run.done());
    CHECK_FALSE(run.next_step().has_value());
    CHECK(run.approve(UserApproval{StepId{kFirst.v + 1}, kUser}, 20).error() == RunError::NothingToRun);

    CHECK(run.start(ObjectId{999}, kGoal, kFirst).error().code == KnowledgeError::Code::UnknownScope);
}

TEST_CASE("a standing grant does not let the runner close a Step without that Step's approval") {
    Tree t;
    t.know(claim(2), kA);
    // Re-create the Governor with a standing grant covering closing kA.
    Policy policy;
    policy.standing_grants.push_back(
        StandingGrant{ContractId{"knowledge.close_scope"}, {ContentRef::of(KnowledgeService::close_payload(kA))}});
    Governor gov{policy, t.contracts, t.table, t.audit};
    CloseTreeRunner run{gov, t.contracts, t.knowledge, t.table, {t.caps, ClaimId{900}}};
    REQUIRE(run.start(kRoot, kGoal, kFirst).has_value());
    const std::size_t audited = t.audit.entries().size();
    CHECK(run.approve(UserApproval{StepId{kFirst.v + 7}, kUser}, 20).error() == RunError::Denied);
    CHECK(run.approve(UserApproval{StepId{}, kUser, GoalId{kGoal.v + 1}}, 20).error() == RunError::Denied);
    // The right Step with a Goal attached is not a Step approval either, even for this plan's Goal.
    CHECK(run.approve(UserApproval{kFirst, kUser, GoalId{kGoal.v + 1}}, 20).error() == RunError::Denied);
    CHECK(run.approve(UserApproval{kFirst, kUser, kGoal}, 20).error() == RunError::Denied);
    CHECK(t.audit.entries().size() == audited);
    CHECK(run.pending_scopes() == std::vector{kA, kB, kRoot});
    CHECK(run.next_step() == kFirst);

    // The matching approval goes through. Today the grant makes the Governor audit the close as
    // Allowed with no approver, even though the runner demanded one. TODO(roadmap M1.7c): a
    // verified approval is recorded as approved_by under a grant too; flip these checks then.
    REQUIRE(run.approve(UserApproval{kFirst, kUser}, 20).has_value());
    REQUIRE(t.audit.entries().size() > audited);
    const AuditRecord& close = t.audit.entries()[audited];
    CHECK(close.contract.view() == "knowledge.close_scope");
    CHECK(close.verdict == Verdict::Allowed);
    CHECK_FALSE(close.approved_by.has_value());
    CHECK(run.pending_scopes() == std::vector{kB, kRoot});
}

TEST_CASE("pending_scopes is the plan's remaining suffix, not the scopes' state") {
    Tree t;
    CloseTreeRunner run = t.runner();
    REQUIRE(run.start(kRoot, kGoal, kFirst).has_value());
    // Another runner closes kA behind this one's back.
    CloseTreeRunner other = t.runner();
    REQUIRE(other.start(kA, kGoal, StepId{80}).has_value());
    REQUIRE(other.approve(UserApproval{StepId{80}, kUser}, 20).has_value());
    CHECK(run.pending_scopes() == std::vector{kA, kB, kRoot});
    // Closing kA revoked its root, so the Governor now denies this runner's Step for it.
    CHECK(run.approve(UserApproval{kFirst, kUser}, 21).error() == RunError::Denied);
    CHECK_FALSE(run.refusal().has_value());
    CHECK(t.knowledge.close_tree_plan(t.caps, kA, kGoal, kFirst).error().code == KnowledgeError::Code::ScopeClosed);
}

TEST_CASE("start reports the Governor's preflight denial, not PlanTooLarge, and closes nothing") {
    Tree t;
    t.know(claim(1), kA);
    // Read is enough to plan the tree but not to close it.
    CapSet read_only;
    for (const ObjectId scope : {kRoot, kA, kB}) {
        read_only.add(*t.table.mint_root(kUser, scope, Rights::Read));
    }
    CloseTreeRunner reader{t.gov, t.contracts, t.knowledge, t.table, {read_only, ClaimId{900}}};
    const auto denied = reader.start(kRoot, kGoal, kFirst);
    REQUIRE_FALSE(denied.has_value());
    CHECK(denied.error().code == KnowledgeError::Code::MissingCapability);
    REQUIRE(reader.denial().has_value());
    CHECK(reader.denial()->reason == DenialReason::MissingCapability);
    CHECK_FALSE(reader.next_step().has_value());
    CHECK(t.knowledge.close_tree_plan(t.caps, kRoot, kGoal, kFirst).has_value());  // nothing closed

    t.sink.ok = false;
    CloseTreeRunner run = t.runner();
    const auto exhausted = run.start(kRoot, kGoal, kFirst);
    REQUIRE_FALSE(exhausted.has_value());
    CHECK(exhausted.error().code == KnowledgeError::Code::AuditUnavailable);
    CHECK_FALSE(run.next_step().has_value());
}

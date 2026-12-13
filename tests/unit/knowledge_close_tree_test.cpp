#include <optional>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/core/plan.hpp"
#include "aios/services/knowledge.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr ObjectId kParent{7};
constexpr ObjectId kRoot{70};
constexpr ObjectId kA{72};
constexpr ObjectId kB{73};
constexpr ObjectId kLeaf{74};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};
constexpr GoalId kGoal{5};
constexpr StepId kFirst{40};
using Code = KnowledgeError::Code;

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

/// kRoot with children kA and kB, and kLeaf under kA; `caps` holds every scope's root.
struct Tree {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(KnowledgeService::register_contracts(r));
        return r;
    }();
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};
    CapSet caps;
    Cap root;

    Tree() {
        CapSet parent;
        parent.add(*table.mint_root(kUser, kParent, Rights::Create));
        create(kRoot, parent, kParent);
        create(kA, caps, kRoot);
        create(kB, caps, kRoot);
        create(kLeaf, caps, kA);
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
        if (scope == kRoot) {
            root = *cap;
        }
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
};

}  // namespace

TEST_CASE("a scope tree closes children first, one approved Step per open scope") {
    Tree t;
    t.know(claim(1), kRoot);
    t.know(claim(2), kA);
    t.know(claim(3, {ClaimId{1}}), kLeaf);  // cites its ancestor's Claim: retracted first
    t.know(claim(4), kB);
    t.know(claim(5), kB);

    const auto planned = t.knowledge.close_tree_plan(t.caps, kRoot, kGoal, kFirst);
    REQUIRE(planned.has_value());
    const Plan& plan = planned->plan;
    CHECK(plan.goal == kGoal);
    CHECK(well_formed(plan));
    REQUIRE(planned->closings.size() == 4);
    CHECK(planned->closings[0].scope == kLeaf);
    CHECK(planned->closings[1].scope == kA);
    CHECK(planned->closings[2].scope == kB);
    CHECK(planned->closings[3].scope == kRoot);
    CHECK(planned->closings[2].targets == std::vector{ClaimId{4}, ClaimId{5}});
    CHECK(plan.steps[0].id == kFirst);
    CHECK(plan.steps[3].id == StepId{kFirst.v + 3});
    CHECK(plan.steps[2].effects.size() == 3);
    CHECK(plan.edges == std::vector<PlanEdge>{{0, 1}, {1, 3}, {2, 3}});
    // Proposing changed nothing.
    CHECK(t.knowledge.list_scopes(t.caps, kRoot).size() == 3);

    // Without approval the Irreversible close is denied; with it each Step runs in order.
    CHECK_FALSE(t.gov.authorize(Proposal<StepSpec>{plan.steps[0], {}, {}, kTrusted, {}, JudgeId{1}}, t.caps, kPlenty)
                    .has_value());
    std::uint64_t next = 900;
    for (std::size_t i = 0; i < plan.steps.size(); ++i) {
        auto auth = t.gov.authorize(Proposal<StepSpec>{plan.steps[i], {}, {}, kTrusted, {}, JudgeId{1}}, t.caps,
                                    kPlenty, UserApproval{plan.steps[i].id, kUser});
        REQUIRE(auth.has_value());
        std::vector<ScopeRetraction> retractions;
        for (const ClaimId target : planned->closings[i].targets) {
            retractions.push_back(ScopeRetraction{target, ClaimId{next++}});
        }
        REQUIRE(t.knowledge.close_scope(*auth, t.table, planned->closings[i].scope, retractions, 20).has_value());
    }
    CHECK(t.knowledge.close_tree_plan(t.caps, kRoot, kGoal, kFirst).error().code == Code::ScopeClosed);
    // knowledge.why says each Claim went with its scope (M2.65); the history stays readable.
    CapTable& table = t.table;
    CapSet reader;
    reader.add(*table.mint_root(kUser, kB, Rights::Read));
    const auto why = t.knowledge.why(reader, ClaimId{4});
    REQUIRE(why.has_value());
    REQUIRE(why->front().retracted.has_value());
    CHECK(why->front().retracted->reason == RetractionReason::scope_closed());
}

TEST_CASE("closed scopes are left out of the plan") {
    Tree t;
    auto leaf = t.knowledge.close_tree_plan(t.caps, kLeaf, kGoal, kFirst);
    REQUIRE(leaf.has_value());
    auto auth = t.gov.authorize(Proposal<StepSpec>{leaf->plan.steps[0], {}, {}, kTrusted, {}, JudgeId{1}}, t.caps,
                                kPlenty, UserApproval{kFirst, kUser});
    REQUIRE(auth.has_value());
    REQUIRE(t.knowledge.close_scope(*auth, t.table, kLeaf, {}, 20).has_value());

    const auto planned = t.knowledge.close_tree_plan(t.caps, kRoot, kGoal, kFirst);
    REQUIRE(planned.has_value());
    REQUIRE(planned->closings.size() == 3);
    CHECK(planned->closings[0].scope == kA);
    CHECK(planned->plan.edges == std::vector<PlanEdge>{{0, 2}, {1, 2}});
}

TEST_CASE("close_tree_plan refuses what close_scope would refuse") {
    Tree t;
    SUBCASE("an unknown scope") {
        CHECK(t.knowledge.close_tree_plan(t.caps, ObjectId{999}, kGoal, kFirst).error().code == Code::UnknownScope);
    }
    SUBCASE("a scope of the tree the caller cannot read") {
        CapSet partial;
        partial.add(*t.table.derive(t.root, Rights::Read));
        CHECK(t.knowledge.close_tree_plan(partial, kRoot, kGoal, kFirst).error().code == Code::NotAuthorized);
    }
    SUBCASE("a child's Claim still cited when its Step runs") {
        t.know(claim(2), kA);
        t.know(claim(1, {ClaimId{2}}), kRoot);  // the parent closes after the child
        const auto refused = t.knowledge.close_tree_plan(t.caps, kRoot, kGoal, kFirst);
        REQUIRE_FALSE(refused.has_value());
        CHECK(refused.error().code == Code::DependentsLive);
        CHECK(refused.error().conflict == ClaimId{1});
    }
    SUBCASE("a scope with more believed Claims than one Step can retract") {
        for (std::uint64_t id = 1; id <= EffectSet::kCapacity; ++id) {
            t.know(claim(id), kB);
        }
        CHECK(t.knowledge.close_tree_plan(t.caps, kRoot, kGoal, kFirst).error().code == Code::PlanTooLarge);
    }
}

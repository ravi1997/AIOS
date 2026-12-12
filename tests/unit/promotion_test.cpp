#include "aios/services/promotion.hpp"

#include <optional>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr PrincipalId kAlice{1};
constexpr PrincipalId kBob{2};
constexpr ObjectId kAliceSpace{100};
constexpr ObjectId kBobSpace{200};
constexpr ObjectId kScope{7};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

CapTable& table() {
    static CapTable t;
    return t;
}

Cap mint(PrincipalId who, ObjectId target, Rights r) {
    return *table().mint_root(who, target, r);
}

CapSet caps(std::initializer_list<Cap> list) {
    CapSet set;
    for (const Cap& c : list) {
        set.add(c);
    }
    return set;
}

Claim remembered(std::uint64_t id, EpistemicStatus status, Label label) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{1};
    c.predicate = "prefers";
    c.object = "tea";
    c.recorded_at = 10;
    c.status = status;
    c.label = label;
    return c;
}

struct Harness {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(MemoryService::register_contracts(r));
        REQUIRE(KnowledgeService::register_contracts(r));
        return r;
    }();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table(), audit};
    MemoryService memory{audit, gov, table(), aios::test::kMemorySecret};
    KnowledgeService knowledge{gov, table()};

    Harness() {
        REQUIRE(memory.open_space(kAliceSpace, kAlice));
        REQUIRE(memory.open_space(kBobSpace, kBob));
    }

    void record(const Claim& c) {
        const StepSpec spec{StepId{9},
                            "record",
                            {Effect{Operation::Create, kAliceSpace, MemoryService::payload_for(c.id),
                                    Reversibility::Reversible, c.label, "memory.record"}},
                            Budget{1, 0, 0}};
        auto auth =
            gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}},
                          caps({mint(kAlice, kAliceSpace, Rights::Create)}), kPlenty, UserApproval{StepId{9}, kAlice});
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "preference").has_value());
    }
};

const CapSet kAliceCaps = caps({mint(kAlice, kAliceSpace, Rights::Read), mint(kAlice, kScope, Rights::Create)});

}  // namespace

TEST_CASE("a trusted memory becomes knowledge through one Governor-checked step") {
    Harness h;
    h.record(remembered(1, EpistemicStatus::UserAsserted, kTrusted));

    const PromotionRequest req{StepId{2}, kAliceSpace, ClaimId{1}, kScope, ClaimId{50}};
    auto proposal = propose_promotion(h.memory, kAliceCaps, req, JudgeId{3});
    REQUIRE(proposal.has_value());
    auto auth = h.gov.authorize(*proposal, kAliceCaps, kPlenty);
    REQUIRE(auth.has_value());
    REQUIRE(execute_promotion(*auth, kAliceCaps, req, h.memory, h.knowledge, 20).has_value());

    const auto k = h.knowledge.find(caps({mint(kAlice, kScope, Rights::Read)}), ClaimId{50});
    REQUIRE(k.has_value());
    CHECK(k->object == "tea");
    CHECK(k->provenance.evidence_claims == std::vector<ClaimId>{ClaimId{1}});
    // The memory itself is untouched.
    CHECK(h.memory.owner_of(ClaimId{1}) == kAlice);
}

TEST_CASE("the step carries the record's real label, so a model inference needs approval") {
    Harness h;
    h.record(remembered(2, EpistemicStatus::UserAsserted, kTrusted));
    Claim inferred = remembered(1, EpistemicStatus::ModelInferred, kUntrusted);
    inferred.provenance.evidence_claims = {ClaimId{2}};  // an inference cites its episodes (M2.19a)
    h.record(inferred);
    const PromotionRequest req{StepId{2}, kAliceSpace, ClaimId{1}, kScope, ClaimId{50}};
    auto proposal = propose_promotion(h.memory, kAliceCaps, req, JudgeId{3});
    REQUIRE(proposal.has_value());
    CHECK(proposal->value.effects.front().argument_label.tainted());

    auto denied = h.gov.authorize(*proposal, kAliceCaps, kPlenty);
    REQUIRE_FALSE(denied.has_value());
    CHECK(denied.error().reason == DenialReason::NeedsApproval);

    auto auth = h.gov.authorize(*proposal, kAliceCaps, kPlenty, UserApproval{StepId{2}, kAlice});
    REQUIRE(auth.has_value());
    REQUIRE(execute_promotion(*auth, kAliceCaps, req, h.memory, h.knowledge, 20).has_value());
    CHECK(h.knowledge.find(caps({mint(kAlice, kScope, Rights::Read)}), ClaimId{50})->status ==
          EpistemicStatus::ModelInferred);
}

TEST_CASE("only the owner can promote: a record shared to Bob stays out of his reach for promotion") {
    Harness h;
    h.record(remembered(1, EpistemicStatus::UserAsserted, kTrusted));
    const CapSet bob = caps({mint(kBob, kBobSpace, Rights::Read), mint(kBob, kScope, Rights::Create)});
    const PromotionRequest req{StepId{2}, kBobSpace, ClaimId{1}, kScope, ClaimId{50}};
    auto proposal = propose_promotion(h.memory, bob, req, JudgeId{3});
    REQUIRE_FALSE(proposal.has_value());
    CHECK(proposal.error() == PromotionError::NoSuchRecord);
}

TEST_CASE("a record forgotten between approval and execution is not promoted") {
    Harness h;
    h.record(remembered(1, EpistemicStatus::UserAsserted, kTrusted));
    const PromotionRequest req{StepId{2}, kAliceSpace, ClaimId{1}, kScope, ClaimId{50}};
    auto proposal = propose_promotion(h.memory, kAliceCaps, req, JudgeId{3});
    REQUIRE(proposal.has_value());
    auto auth = h.gov.authorize(*proposal, kAliceCaps, kPlenty);
    REQUIRE(auth.has_value());

    const StepSpec forget{StepId{3},
                          "forget",
                          {Effect{Operation::Delete, kAliceSpace, MemoryService::payload_for(ClaimId{1}),
                                  Reversibility::Irreversible, kTrusted, "memory.forget"}},
                          Budget{1, 0, 0}};
    auto fauth =
        h.gov.authorize(Proposal<StepSpec>{forget, {}, {}, kTrusted, {}, JudgeId{1}},
                        caps({mint(kAlice, kAliceSpace, Rights::Delete)}), kPlenty, UserApproval{StepId{3}, kAlice});
    REQUIRE(fauth.has_value());
    REQUIRE(h.memory.forget(*fauth, ClaimId{1}).has_value());

    CHECK(execute_promotion(*auth, kAliceCaps, req, h.memory, h.knowledge, 20).error() == PromotionError::NoSuchRecord);
    CHECK(h.knowledge.size() == 0);
}

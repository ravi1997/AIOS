#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr PrincipalId kUser{1};
constexpr ObjectId kScope{7};
constexpr ObjectId kOther{8};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

Claim fact(std::uint64_t id) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{100 + id};
    c.predicate = "works_at";
    c.object = "acme";
    c.recorded_at = 10;
    c.status = EpistemicStatus::UserAsserted;
    return c;
}

struct Harness {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(KnowledgeService::register_contracts(r));
        return r;
    }();
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};

    CapSet caps(ObjectId scope, Rights r) {
        CapSet set;
        set.add(*table.mint_root(kUser, scope, r));
        return set;
    }

    Authorized<StepSpec> authorize(const char* contract, Operation op, ObjectId scope, ClaimId id, Rights rights) {
        const Effect e{op,       scope,   ContentRef::of(KnowledgeService::payload_for(id)), Reversibility::Reversible,
                       kTrusted, contract};
        const StepSpec spec{StepId{1}, StepName{contract}, {e}, Budget{1, 0, 0}};
        auto auth =
            gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, caps(scope, rights), kPlenty);
        REQUIRE(auth.has_value());
        return *auth;
    }

    void know(std::uint64_t id, ObjectId scope = kScope) {
        REQUIRE(knowledge
                    .assert_claim(authorize("knowledge.assert", Operation::Create, scope, ClaimId{id}, Rights::Create),
                                  fact(id))
                    .has_value());
    }

    void retract(std::uint64_t id, Instant at, RetractionReason why = RetractionReason::user(),
                 ObjectId scope = kScope) {
        REQUIRE(knowledge
                    .retract(authorize("knowledge.retract", Operation::Write, scope, ClaimId{id}, Rights::Write),
                             ClaimId{id}, ClaimId{900 + id}, at, why)
                    .has_value());
    }
};

}  // namespace

TEST_CASE("retractions lists what was removed from a scope since a time, oldest first, with reasons") {
    Harness h;
    for (const std::uint64_t id : {1U, 2U, 3U, 4U}) {
        h.know(id);
    }
    h.know(5, kOther);
    // The log is append-only in record time; two retractions at 20 are listed by Claim id.
    h.retract(4, 20);
    h.retract(2, 20);
    h.retract(3, 30, RetractionReason::forgotten(ClaimId{77}));
    h.retract(5, 35, RetractionReason::user(), kOther);
    h.retract(1, 40);

    const auto all = h.knowledge.retractions(h.caps(kScope, Rights::Read), kScope, 0);
    REQUIRE(all.has_value());
    REQUIRE(all->size() == 4);
    CHECK((*all)[0].claim.id == ClaimId{2});
    CHECK((*all)[0].at == 20);
    CHECK((*all)[1].claim.id == ClaimId{4});
    CHECK((*all)[2].claim.id == ClaimId{3});
    CHECK((*all)[2].note.reason == RetractionReason::forgotten(ClaimId{77}));
    CHECK((*all)[3].claim.id == ClaimId{1});
    CHECK((*all)[3].note.retraction == ClaimId{901});
    CHECK((*all)[3].claim.object == "acme");  // the Claim as it was believed

    const auto recent = h.knowledge.retractions(h.caps(kScope, Rights::Read), kScope, 30);
    REQUIRE(recent.has_value());
    REQUIRE(recent->size() == 2);
    CHECK((*recent)[0].claim.id == ClaimId{3});
}

TEST_CASE("retractions needs Read on the scope") {
    Harness h;
    h.know(1);
    h.retract(1, 20);
    CHECK(h.knowledge.retractions(h.caps(kOther, Rights::Read), kScope, 0).error().code ==
          KnowledgeError::Code::MissingCapability);
    CHECK(h.knowledge.retractions(h.caps(kScope, Rights::Write), kScope, 0).error().code ==
          KnowledgeError::Code::MissingCapability);
}

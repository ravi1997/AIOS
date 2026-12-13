#include <optional>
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
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

CapTable& table() {
    static CapTable t;
    return t;
}

CapSet caps(Rights r) {
    CapSet set;
    set.add(*table().mint_root(kUser, kScope, r));
    return set;
}

Claim fact(std::uint64_t id, std::string object) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{100};
    c.predicate = "works_at";
    c.object = std::move(object);
    c.recorded_at = 10;
    c.status = EpistemicStatus::UserAsserted;
    c.label = kTrusted;
    return c;
}

struct Harness {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(KnowledgeService::register_contracts(r));
        return r;
    }();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table(), audit};
    KnowledgeService knowledge{gov, table()};

    Authorized<StepSpec> authorize(const ContractId& contract, Operation op, std::string payload, Label label,
                                   Rights rights) {
        const Effect e{op, kScope, ContentRef::of(payload), Reversibility::Reversible, label, contract};
        const StepSpec spec{StepId{1}, StepName{contract.view()}, {e}, Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, caps(rights), kPlenty,
                                  UserApproval{StepId{1}, kUser});
        REQUIRE(auth.has_value());
        return *auth;
    }

    void assert_fact(const Claim& c) {
        REQUIRE(knowledge
                    .assert_claim(authorize("knowledge.assert", Operation::Create, KnowledgeService::payload_for(c.id),
                                            kTrusted, Rights::Create),
                                  c)
                    .has_value());
    }

    /// Promotes a model inference (a Judgment's output, `source`) drawn from `evidence`.
    void infer(std::uint64_t source, std::uint64_t as, std::vector<ClaimId> evidence) {
        Claim c = fact(source, "inferred");
        c.predicate = "likely_lives_in";
        c.status = EpistemicStatus::ModelInferred;
        c.label = kUntrusted;
        c.provenance.evidence_claims = std::move(evidence);
        auto auth = authorize("knowledge.promote", Operation::Create,
                              KnowledgeService::promote_payload(c.id, ClaimId{as}), kUntrusted, Rights::Create);
        REQUIRE(knowledge.promote(auth, c, ClaimId{as}, 20).has_value());
    }

    std::expected<void, KnowledgeError> retract(std::uint64_t target, std::uint64_t as) {
        return knowledge.retract(authorize("knowledge.retract", Operation::Write,
                                           KnowledgeService::payload_for(ClaimId{target}), kTrusted, Rights::Write),
                                 ClaimId{target}, ClaimId{as}, 30);
    }
};

}  // namespace

TEST_CASE("a promoted inference keeps its source's evidence") {
    Harness h;
    h.assert_fact(fact(1, "acme"));
    h.infer(50, 10, {ClaimId{1}});
    CHECK(h.knowledge.find(caps(Rights::Read), ClaimId{10})->provenance.evidence_claims ==
          std::vector<ClaimId>{ClaimId{50}, ClaimId{1}});
    CHECK(*h.knowledge.dependents(caps(Rights::Read), ClaimId{1}) == std::vector<ClaimId>{ClaimId{10}});
}

TEST_CASE("a Claim cannot be retracted while an inference drawn from it is still believed") {
    Harness h;
    h.assert_fact(fact(1, "acme"));
    h.infer(50, 10, {ClaimId{1}});
    h.infer(51, 11, {ClaimId{10}});  // an inference from the inference

    const auto refused = h.retract(1, 90);
    REQUIRE_FALSE(refused.has_value());
    CHECK(refused.error().code == KnowledgeError::Code::DependentsLive);
    CHECK(refused.error().conflict == ClaimId{10});
    CHECK(h.retract(10, 91).error().conflict == ClaimId{11});

    // Leaves first, each its own audited retraction; then the evidence itself.
    REQUIRE(h.retract(11, 92).has_value());
    REQUIRE(h.retract(10, 93).has_value());
    CHECK(h.knowledge.dependents(caps(Rights::Read), ClaimId{1})->empty());
    REQUIRE(h.retract(1, 94).has_value());

    const AsOf later{.valid_at = 40, .known_at = 40};
    CHECK(h.knowledge.query(caps(Rights::Read), kScope, {}, later)->empty());
}

TEST_CASE("dependents needs Read on the scope") {
    Harness h;
    h.assert_fact(fact(1, "acme"));
    CHECK(h.knowledge.dependents(caps(Rights::Write), ClaimId{1}).error().code ==
          KnowledgeError::Code::MissingCapability);
    CHECK(h.knowledge.dependents(caps(Rights::Read), ClaimId{999}).error().code == KnowledgeError::Code::UnknownClaim);
}

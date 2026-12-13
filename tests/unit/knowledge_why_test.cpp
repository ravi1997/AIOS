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

CapSet caps(Rights r, ObjectId scope = kScope) {
    CapSet set;
    set.add(*table().mint_root(kUser, scope, r));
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
        const Effect e{op, kScope, ContentRef::of(std::move(payload)), Reversibility::Reversible, label, contract};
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

namespace {

std::vector<std::uint64_t> ids(const std::vector<WhyStep>& chain) {
    std::vector<std::uint64_t> out;
    for (const WhyStep& s : chain) {
        out.push_back(s.id.v);
    }
    return out;
}

}  // namespace

TEST_CASE("why walks the evidence chain back to its sources, breadth first") {
    Harness h;
    h.assert_fact(fact(1, "acme"));
    h.assert_fact(fact(2, "berlin"));
    h.infer(50, 10, {ClaimId{1}, ClaimId{2}});  // cites 50 (the Judgment's claim), then 1 and 2
    h.infer(51, 11, {ClaimId{10}, ClaimId{1}});

    auto chain = h.knowledge.why(caps(Rights::Read), ClaimId{11});
    REQUIRE(chain.has_value());
    CHECK(ids(*chain) == std::vector<std::uint64_t>{11, 51, 10, 1, 50, 2});
    // Knowledge Claims come with their content and what they cite; sources outside Knowledge
    // (here the Judgments' own ids) are leaves without content.
    CHECK((*chain)[0].claim.has_value());
    CHECK((*chain)[0].cites == std::vector<ClaimId>{ClaimId{51}, ClaimId{10}, ClaimId{1}});
    CHECK_FALSE((*chain)[1].claim.has_value());
    CHECK((*chain)[1].cites.empty());
    CHECK((*chain)[3].claim->object == "acme");
    CHECK((*chain)[3].cites.empty());
}

TEST_CASE("why needs Read on the Claim's scope and a known Claim") {
    Harness h;
    h.assert_fact(fact(1, "acme"));
    CHECK(h.knowledge.why(caps(Rights::Write), ClaimId{1}).error().code == KnowledgeError::Code::MissingCapability);
    CHECK(h.knowledge.why(caps(Rights::Read), ClaimId{999}).error().code == KnowledgeError::Code::UnknownClaim);
    CHECK(h.knowledge.why(caps(Rights::Read), ClaimId{1})->size() == 1);
}

TEST_CASE("why shows who retracted a Claim and why (M2.65)") {
    Harness h;
    h.assert_fact(fact(1, "acme"));
    h.assert_fact(fact(2, "globex"));
    const auto retract = [&] {
        return h.authorize("knowledge.retract", Operation::Write, KnowledgeService::payload_for(ClaimId{1}), kTrusted,
                           Rights::Write);
    };
    // Only close_scope may say a scope was closed.
    CHECK(h.knowledge.retract(retract(), ClaimId{1}, ClaimId{90}, 30, RetractionReason::scope_closed()).error().code ==
          KnowledgeError::Code::NotAuthorized);
    REQUIRE(h.knowledge.retract(retract(), ClaimId{1}, ClaimId{90}, 30).has_value());

    const auto why = h.knowledge.why(caps(Rights::Read), ClaimId{1});
    REQUIRE(why.has_value());
    REQUIRE(why->front().retracted.has_value());
    CHECK(why->front().retracted->retraction == ClaimId{90});
    CHECK(why->front().retracted->reason == RetractionReason::user());
    CHECK_FALSE(why->front().retracted->reason.source().has_value());
    // A believed Claim carries no note.
    CHECK_FALSE(h.knowledge.why(caps(Rights::Read), ClaimId{2})->front().retracted.has_value());
}

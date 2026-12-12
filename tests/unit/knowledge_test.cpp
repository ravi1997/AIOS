#include "aios/services/knowledge.hpp"

#include <optional>
#include <string>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr ObjectId kScope{7};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

ContractRegistry registry() {
    ContractRegistry r = ContractRegistry::builtin();
    REQUIRE(KnowledgeService::register_contracts(r));
    return r;
}

CapTable& table() {
    static CapTable t;
    return t;
}

CapSet caps(Rights r, ObjectId target = kScope) {
    CapSet set;
    set.add(*table().mint_root(kUser, target, r));
    return set;
}

Claim claim(std::uint64_t id, EpistemicStatus status = EpistemicStatus::Observed, Label label = kTrusted) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{100};
    c.predicate = "colour";
    c.object = "red";
    c.recorded_at = 10;
    c.status = status;
    c.label = label;
    return c;
}

/// Runs one knowledge operation through a real Governor, as a Step would.
struct Harness {
    ContractRegistry contracts = registry();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table(), audit};
    KnowledgeService knowledge{gov, table()};

    std::expected<Authorized<StepSpec>, Denial> authorize(const ContractId& contract, Operation op, ClaimId arg,
                                                          Label arg_label, const CapSet& held,
                                                          std::optional<UserApproval> approval = std::nullopt) {
        const Effect e{op, kScope, KnowledgeService::payload_for(arg), Reversibility::Reversible, arg_label, contract};
        const StepSpec spec{StepId{1}, contract, {e}, Budget{1, 0, 0}};
        return gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty, approval);
    }

    void assert_ok(const Claim& c) {
        auto auth = authorize("knowledge.assert", Operation::Create, c.id, c.label, caps(Rights::Create));
        REQUIRE(auth.has_value());
        REQUIRE(knowledge.assert_claim(*auth, c).has_value());
    }
};

}  // namespace

TEST_CASE("knowledge registers its four contracts") {
    const ContractRegistry r = registry();
    for (const char* id : {"knowledge.query", "knowledge.assert", "knowledge.retract", "knowledge.promote"}) {
        CHECK(r.find(id) != nullptr);
    }
    CHECK(r.find("knowledge.query")->effect == EffectClass::ReadLocal);
    CHECK(r.find("knowledge.assert")->effect == EffectClass::WriteLocal);
}

TEST_CASE("an asserted claim is readable by anyone holding Read on its scope, and only by them") {
    Harness h;
    h.assert_ok(claim(1));
    const AsOf now{.valid_at = 10, .known_at = 10};

    auto shared = h.knowledge.query(caps(Rights::Read), kScope, {}, now);
    REQUIRE(shared.has_value());
    CHECK(shared->size() == 1);

    CHECK(h.knowledge.query(caps(Rights::Write), kScope, {}, now).error().code ==
          KnowledgeError::Code::MissingCapability);
    CHECK(h.knowledge.query(caps(Rights::Read, ObjectId{8}), kScope, {}, now).error().code ==
          KnowledgeError::Code::MissingCapability);
    // A different scope holds nothing.
    CHECK(h.knowledge.query(caps(Rights::Read, ObjectId{8}), ObjectId{8}, {}, now)->empty());
}

TEST_CASE("assert rejects model-inferred claims: they enter only by promotion") {
    Harness h;
    const Claim inferred = claim(1, EpistemicStatus::ModelInferred, kUntrusted);
    auto auth = h.authorize("knowledge.assert", Operation::Create, inferred.id, kUntrusted, caps(Rights::Create),
                            UserApproval{StepId{1}, kUser});
    REQUIRE(auth.has_value());
    CHECK(h.knowledge.assert_claim(*auth, inferred).error().code == KnowledgeError::Code::ModelInferredRejected);
}

TEST_CASE("an authorization covers only the claim, scope and operation it names") {
    Harness h;
    auto auth = h.authorize("knowledge.assert", Operation::Create, ClaimId{1}, kTrusted, caps(Rights::Create));
    REQUIRE(auth.has_value());
    CHECK(h.knowledge.assert_claim(*auth, claim(2)).error().code == KnowledgeError::Code::NotAuthorized);
    CHECK(h.knowledge.retract(*auth, ClaimId{1}, ClaimId{3}, 20).error().code == KnowledgeError::Code::NotAuthorized);
}

TEST_CASE("assert refuses a claim more tainted than the Governor was told") {
    Harness h;
    const Claim tainted = claim(1, EpistemicStatus::Observed, kUntrusted);
    auto auth = h.authorize("knowledge.assert", Operation::Create, tainted.id, kTrusted, caps(Rights::Create));
    REQUIRE(auth.has_value());
    CHECK(h.knowledge.assert_claim(*auth, tainted).error().code == KnowledgeError::Code::LabelMismatch);
}

TEST_CASE("retract adds a superseding claim; history keeps the original") {
    Harness h;
    h.assert_ok(claim(1));
    auto auth = h.authorize("knowledge.retract", Operation::Write, ClaimId{1}, kTrusted, caps(Rights::Write));
    REQUIRE(auth.has_value());
    REQUIRE(h.knowledge.retract(*auth, ClaimId{1}, ClaimId{2}, 20).has_value());

    auto now = h.knowledge.query(caps(Rights::Read), kScope, {}, AsOf{.valid_at = 10, .known_at = 20});
    CHECK(now->empty());
    auto before = h.knowledge.query(caps(Rights::Read), kScope, {}, AsOf{.valid_at = 10, .known_at = 19});
    CHECK(before->size() == 1);
    CHECK(h.knowledge.log().size() == 2);
    CHECK(h.knowledge.log().find(ClaimId{2})->supersedes == ClaimId{1});
}

TEST_CASE("promoting a model inference needs user approval") {
    Harness h;
    const Claim inferred = claim(1, EpistemicStatus::ModelInferred, kUntrusted);

    SUBCASE("the Governor refuses without approval, because the claim argument is tainted") {
        auto auth = h.authorize("knowledge.promote", Operation::Create, inferred.id, kUntrusted, caps(Rights::Create));
        REQUIRE_FALSE(auth.has_value());
        CHECK(auth.error().reason == DenialReason::NeedsApproval);
    }
    SUBCASE("declaring a model inference trusted to dodge approval is refused by the service") {
        Claim laundered = inferred;
        laundered.label = kTrusted;
        auto auth = h.authorize("knowledge.promote", Operation::Create, inferred.id, kTrusted, caps(Rights::Create));
        REQUIRE(auth.has_value());
        CHECK(h.knowledge.promote(*auth, laundered, ClaimId{2}, 20).error().code ==
              KnowledgeError::Code::LabelMismatch);
    }
    SUBCASE("with approval the claim enters, keeping its status and label and citing its source") {
        auto auth = h.authorize("knowledge.promote", Operation::Create, inferred.id, kUntrusted, caps(Rights::Create),
                                UserApproval{StepId{1}, kUser});
        REQUIRE(auth.has_value());
        REQUIRE(h.knowledge.promote(*auth, inferred, ClaimId{2}, 20).has_value());
        const Claim* promoted = h.knowledge.log().find(ClaimId{2});
        REQUIRE(promoted != nullptr);
        CHECK(promoted->status == EpistemicStatus::ModelInferred);
        CHECK(promoted->label.tainted());
        CHECK(promoted->recorded_at == 20);
        CHECK(promoted->provenance.evidence_claims == std::vector<ClaimId>{ClaimId{1}});
        CHECK(promoted->provenance.step == StepId{1});
    }
}

TEST_CASE("promoting a trusted memory claim needs no approval") {
    Harness h;
    const Claim remembered = claim(1, EpistemicStatus::UserAsserted);
    auto auth = h.authorize("knowledge.promote", Operation::Create, remembered.id, kTrusted, caps(Rights::Create));
    REQUIRE(auth.has_value());
    CHECK(h.knowledge.promote(*auth, remembered, ClaimId{2}, 20).has_value());
}

TEST_CASE("a forged capability reads nothing") {
    Harness h;
    h.assert_ok(claim(1));
    CapSet forged;
    forged.add(Cap{CapId{77}, kScope, Rights::Read, kUser});  // built from fields, never minted
    CHECK(h.knowledge.query(forged, kScope, {}, AsOf{.valid_at = 10, .known_at = 10}).error().code ==
          KnowledgeError::Code::MissingCapability);
}

TEST_CASE("revoking a capability after authorization stops the write") {
    Harness h;
    const CapSet held = caps(Rights::Create);
    auto auth = h.authorize("knowledge.assert", Operation::Create, ClaimId{1}, kTrusted, held);
    REQUIRE(auth.has_value());
    table().revoke(held.caps().front().id);
    CHECK(h.knowledge.assert_claim(*auth, claim(1)).error().code == KnowledgeError::Code::MissingCapability);
    CHECK(h.knowledge.log().size() == 0);
    CHECK(h.audit.entries().back().verdict == Verdict::Aborted);
}

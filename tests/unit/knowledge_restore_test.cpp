#include <optional>
#include <string>
#include <utility>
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

Claim fact(std::uint64_t id, std::vector<ClaimId> evidence = {}) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{100 + id};
    c.predicate = "works_at";
    c.object = "acme";
    c.recorded_at = 10;
    c.status = EpistemicStatus::UserAsserted;
    c.provenance.evidence_claims = std::move(evidence);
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
    Governor gov;
    KnowledgeService knowledge{gov, table};

    explicit Harness(Policy policy = {}) : gov{std::move(policy), contracts, table, audit} {}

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

    void know(std::uint64_t id, std::vector<ClaimId> evidence = {}) {
        REQUIRE(knowledge
                    .assert_claim(authorize("knowledge.assert", Operation::Create, kScope, ClaimId{id}, Rights::Create),
                                  fact(id, std::move(evidence)))
                    .has_value());
    }

    /// A knowledge.restore Step for `target` as `new_id`, approved by the user unless `approve` is false.
    std::expected<Authorized<StepSpec>, Denial> restore_auth(std::uint64_t target, std::uint64_t new_id,
                                                             bool approve = true, Label label = kTrusted) {
        const Effect e{Operation::Write,
                       kScope,
                       ContentRef::of(KnowledgeService::restore_payload(ClaimId{target}, ClaimId{new_id})),
                       Reversibility::Compensable,
                       label,
                       "knowledge.restore"};
        const StepSpec spec{StepId{3}, StepName{"knowledge.restore"}, {e}, Budget{1, 0, 0}};
        return gov.authorize(Proposal<StepSpec>{spec, {}, {}, label, {}, JudgeId{1}},
                             caps(kScope, Rights::Read | Rights::Write), kPlenty,
                             approve ? std::optional{UserApproval{StepId{3}, kUser}} : std::nullopt);
    }

    std::expected<void, KnowledgeError> restore(std::uint64_t target, std::uint64_t new_id, Instant at) {
        auto auth = restore_auth(target, new_id);
        REQUIRE(auth.has_value());
        return knowledge.restore(*auth, ClaimId{target}, ClaimId{new_id}, at);
    }

    void retract(std::uint64_t id, Instant at, RetractionReason why = RetractionReason::user()) {
        REQUIRE(knowledge
                    .retract(authorize("knowledge.retract", Operation::Write, kScope, ClaimId{id}, Rights::Write),
                             ClaimId{id}, ClaimId{900 + id}, at, why)
                    .has_value());
    }
};

}  // namespace

TEST_CASE("a Claim the user retracted can be restored once, with the user's approval, citing the retraction") {
    Harness h;
    h.know(1);
    h.know(2, {ClaimId{1}});
    h.retract(2, 20);
    const CapSet reader = h.caps(kScope, Rights::Read);

    CHECK(h.restore_auth(2, 12, false).error().reason == DenialReason::NeedsApproval);
    REQUIRE(h.restore(2, 12, 30).has_value());
    const auto back = h.knowledge.believed(reader, ClaimId{12});
    REQUIRE(back.has_value());
    CHECK(back->claim.object == "acme");
    CHECK(back->claim.provenance.evidence_claims == std::vector{ClaimId{902}, ClaimId{1}});
    CHECK(back->claim.provenance.step == StepId{3});
    CHECK_FALSE(back->claim.supersedes.has_value());
    // The retraction stays in the log, and Claim 2 itself stays retracted.
    CHECK(h.knowledge.retraction(reader, ClaimId{2}).has_value());
    CHECK_FALSE(h.knowledge.believed(reader, ClaimId{2}).has_value());
    // Its evidence now has a believed dependent again.
    CHECK(*h.knowledge.dependents(reader, ClaimId{1}) == std::vector{ClaimId{12}});

    CHECK(h.restore(2, 13, 40).error().code == KnowledgeError::Code::NotRestorable);
}

TEST_CASE("restoring a trusted Claim needs approval unless the user's own policy waives it") {
    SUBCASE("default policy: asked, then allowed with the approver audited") {
        Harness h;
        h.know(2);
        h.retract(2, 20);
        CHECK(h.restore_auth(2, 12, false).error().reason == DenialReason::NeedsApproval);
        const std::size_t audited = h.audit.entries().size();
        REQUIRE(h.restore(2, 12, 30).has_value());
        CHECK(h.audit.entries()[audited].verdict == Verdict::Approved);
        CHECK(h.audit.entries()[audited].approved_by == std::optional<PrincipalId>{kUser});
    }
    SUBCASE("a policy auto-approving Compensable effects: allowed, audited as Allowed") {
        Harness h{Policy{Reversibility::Compensable, {}}};
        h.know(2);
        h.retract(2, 20);
        const std::size_t audited = h.audit.entries().size();
        auto auth = h.restore_auth(2, 12, false);
        REQUIRE(auth.has_value());
        CHECK(h.audit.entries()[audited].verdict == Verdict::Allowed);
        CHECK(h.knowledge.restore(*auth, ClaimId{2}, ClaimId{12}, 30).has_value());
    }
    SUBCASE("a standing grant for exactly this restore: allowed without asking") {
        Harness h{
            Policy{Reversibility::Reversible,
                   {StandingGrant{ContractId{"knowledge.restore"},
                                  {ContentRef::of(KnowledgeService::restore_payload(ClaimId{2}, ClaimId{12}))}}}}};
        h.know(2);
        h.know(3);
        h.retract(2, 20);
        h.retract(3, 21);
        auto auth = h.restore_auth(2, 12, false);
        REQUIRE(auth.has_value());
        CHECK(h.knowledge.restore(*auth, ClaimId{2}, ClaimId{12}, 30).has_value());
        // The grant covers only that call.
        CHECK(h.restore_auth(3, 13, false).error().reason == DenialReason::NeedsApproval);
    }
}

TEST_CASE("restore refuses a tainted Claim the Governor was told is trusted, even under a permissive policy") {
    Harness h{Policy{Reversibility::Compensable, {}}};
    Claim tainted = fact(4);
    tainted.label = kUntrusted;
    const Effect e{Operation::Create,         kScope,     ContentRef::of(KnowledgeService::payload_for(tainted.id)),
                   Reversibility::Reversible, kUntrusted, "knowledge.assert"};
    const StepSpec spec{StepId{2}, StepName{"assert"}, {e}, Budget{1, 0, 0}};
    auto asserted = h.gov.authorize(Proposal<StepSpec>{spec, {}, {}, kUntrusted, {}, JudgeId{1}},
                                    h.caps(kScope, Rights::Create), kPlenty, UserApproval{StepId{2}, kUser});
    REQUIRE(asserted.has_value());
    REQUIRE(h.knowledge.assert_claim(*asserted, tainted).has_value());
    h.retract(4, 20);
    const CapSet reader = h.caps(kScope, Rights::Read);

    // Declared trusted, the Governor allows it without asking; Knowledge refuses to append it.
    auto understated = h.restore_auth(4, 14, false);
    REQUIRE(understated.has_value());
    CHECK(h.knowledge.restore(*understated, ClaimId{4}, ClaimId{14}, 30).error().code ==
          KnowledgeError::Code::LabelMismatch);
    CHECK_FALSE(h.knowledge.believed(reader, ClaimId{14}).has_value());
    // Declared honestly, the Governor needs the user's approval, and the label survives.
    CHECK(h.restore_auth(4, 14, false, kUntrusted).error().reason == DenialReason::NeedsApproval);
    auto honest = h.restore_auth(4, 14, true, kUntrusted);
    REQUIRE(honest.has_value());
    REQUIRE(h.knowledge.restore(*honest, ClaimId{4}, ClaimId{14}, 31).has_value());
    const auto back = h.knowledge.believed(reader, ClaimId{14});
    REQUIRE(back.has_value());
    CHECK(back->claim.label.tainted());
}

TEST_CASE("restore refuses what the user did not retract, and Claims whose evidence is gone") {
    Harness h;
    h.know(1);
    h.know(2, {ClaimId{1}});
    h.know(3);
    SUBCASE("a believed Claim") {
        CHECK(h.restore(3, 13, 30).error().code == KnowledgeError::Code::NotRestorable);
    }
    SUBCASE("a Claim retracted because its source was forgotten") {
        h.retract(3, 20, RetractionReason::forgotten(ClaimId{77}));
        CHECK(h.restore(3, 13, 30).error().code == KnowledgeError::Code::NotRestorable);
    }
    SUBCASE("a Claim whose Knowledge evidence was retracted too") {
        h.retract(2, 20);
        h.retract(1, 21);
        CHECK(h.restore(2, 12, 30).error().code == KnowledgeError::Code::NotRestorable);
        CHECK(h.restore(1, 11, 30).has_value());
    }
    SUBCASE("an unknown Claim") {
        CHECK(h.restore(99, 19, 30).error().code == KnowledgeError::Code::UnknownClaim);
    }
}

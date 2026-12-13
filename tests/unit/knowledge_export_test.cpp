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

constexpr ObjectId kParent{7};
constexpr ObjectId kScope{70};
constexpr ObjectId kOther{71};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};
using Code = KnowledgeError::Code;

ContractRegistry registry() {
    ContractRegistry r = ContractRegistry::builtin();
    REQUIRE(KnowledgeService::register_contracts(r));
    return r;
}

Claim claim(std::uint64_t id, std::vector<ClaimId> evidence = {}) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{100 + id};
    c.predicate = "colour";
    c.object = "red";
    c.recorded_at = 10;
    c.status = EpistemicStatus::Observed;
    c.label = kTrusted;
    c.provenance.evidence_claims = std::move(evidence);
    return c;
}

struct Harness {
    ContractRegistry contracts = registry();
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};
    Cap root;
    Cap other_root;

    Harness() {
        CapSet parent;
        parent.add(*table.mint_root(kUser, kParent, Rights::Create));
        root = create(kScope, parent);
        other_root = create(kOther, parent);
    }

    Cap create(ObjectId scope, const CapSet& parent, std::optional<std::size_t> limit = std::nullopt) {
        auto auth = authorize(
            {effect("knowledge.create_scope", Operation::Create, kParent, KnowledgeService::scope_payload(scope))},
            parent);
        REQUIRE(auth.has_value());
        auto cap = knowledge.create_scope(*auth, table, scope, limit);
        REQUIRE(cap.has_value());
        return *cap;
    }

    static Effect effect(const ContractId& contract, Operation op, ObjectId target, const std::string& payload,
                         Reversibility rev = Reversibility::Reversible) {
        return Effect{op, target, ContentRef::of(payload), rev, kTrusted, contract};
    }

    std::expected<Authorized<StepSpec>, Denial> authorize(std::vector<Effect> effects, const CapSet& caps,
                                                          std::optional<UserApproval> approval = std::nullopt) {
        const StepSpec spec{StepId{1}, StepName{"step"}, std::move(effects), Budget{1, 0, 0}};
        return gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, caps, kPlenty, approval);
    }

    CapSet mine(const Cap& c) const {
        CapSet set;
        set.add(c);
        return set;
    }

    std::expected<void, KnowledgeError> try_know(const Claim& c, ObjectId scope = kScope) {
        auto auth =
            authorize({effect("knowledge.assert", Operation::Create, scope, KnowledgeService::payload_for(c.id))},
                      mine(scope == kScope ? root : other_root));
        REQUIRE(auth.has_value());
        return knowledge.assert_claim(*auth, c);
    }

    void know(const Claim& c, ObjectId scope = kScope) { REQUIRE(try_know(c, scope).has_value()); }

    std::expected<void, KnowledgeError> retract(std::uint64_t target, std::uint64_t id) {
        auto auth = authorize(
            {effect("knowledge.retract", Operation::Write, kScope, KnowledgeService::payload_for(ClaimId{target}))},
            mine(root));
        REQUIRE(auth.has_value());
        return knowledge.retract(*auth, ClaimId{target}, ClaimId{id}, 20);
    }

    std::expected<void, KnowledgeError> promote(const Claim& source, std::uint64_t id) {
        auto auth = authorize({effect("knowledge.promote", Operation::Create, kScope,
                                      KnowledgeService::promote_payload(source.id, ClaimId{id}))},
                              mine(root));
        REQUIRE(auth.has_value());
        return knowledge.promote(*auth, source, ClaimId{id}, 20);
    }

    std::expected<std::vector<Claim>, KnowledgeError> export_scope(ObjectId scope, ObjectId named) {
        auto auth = authorize(
            {effect("knowledge.export_scope", Operation::Read, scope, KnowledgeService::export_payload(named))},
            mine(scope == kScope ? root : other_root));
        REQUIRE(auth.has_value());
        return knowledge.export_scope(*auth, named, AsOf{.valid_at = 20, .known_at = 20});
    }

    std::expected<void, KnowledgeError> import_into(ObjectId scope, const std::vector<Claim>& bundle,
                                                    std::size_t effects) {
        std::vector<Effect> fx;
        for (std::size_t i = 0; i < effects && i < bundle.size(); ++i) {
            fx.push_back(
                effect("knowledge.assert", Operation::Create, scope, KnowledgeService::payload_for(bundle[i].id)));
        }
        auto auth = authorize(std::move(fx), mine(scope == kScope ? root : other_root));
        REQUIRE(auth.has_value());
        return knowledge.import_scope(*auth, scope, bundle);
    }
};

Claim renumbered(Claim c, std::uint64_t id, std::vector<ClaimId> evidence = {}) {
    c.id = ClaimId{id};
    c.provenance.evidence_claims = std::move(evidence);
    return c;
}

}  // namespace

TEST_CASE("export gives the scope's believed Claims with provenance, as one audited read") {
    Harness h;
    h.know(claim(1));
    h.know(claim(2, {ClaimId{1}}));
    h.know(claim(3));
    REQUIRE(h.retract(3, 903).has_value());
    auto out = h.export_scope(kScope, kScope);
    REQUIRE(out.has_value());
    REQUIRE(out->size() == 2);
    CHECK((*out)[0].id == ClaimId{1});
    CHECK((*out)[1].provenance.evidence_claims == std::vector<ClaimId>{ClaimId{1}});
    // The authorisation names one scope; it cannot read another.
    auto other = h.export_scope(kScope, kOther);
    REQUIRE_FALSE(other.has_value());
    CHECK(other.error().code == Code::NotAuthorized);
}

TEST_CASE("import asserts each Claim of a bundle, citations first, each as its own effect") {
    Harness h;
    const std::vector<Claim> bundle{renumbered(claim(1), 11), renumbered(claim(2), 12, {ClaimId{11}})};
    REQUIRE(h.import_into(kOther, bundle, 2).has_value());
    auto got = h.knowledge.query(h.mine(h.other_root), kOther, {}, AsOf{.valid_at = 20, .known_at = 20});
    REQUIRE(got.has_value());
    CHECK(got->size() == 2);
}

TEST_CASE("import checks the whole bundle before asserting anything") {
    Harness h;
    // A citation that is neither in the bundle before it nor in Knowledge.
    const std::vector<Claim> dangling{renumbered(claim(1), 11), renumbered(claim(2), 12, {ClaimId{77}})};
    auto r = h.import_into(kOther, dangling, 2);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().code == Code::UnknownClaim);
    CHECK(r.error().conflict == ClaimId{77});
    // A Claim with no assert effect of its own.
    auto missing = h.import_into(kOther, {renumbered(claim(1), 21), renumbered(claim(2), 22)}, 1);
    REQUIRE_FALSE(missing.has_value());
    CHECK(missing.error().code == Code::NotAuthorized);
    // A model inference must be promoted again, with approval, not imported.
    Claim inferred = renumbered(claim(1), 31);
    inferred.status = EpistemicStatus::ModelInferred;
    auto model = h.import_into(kOther, {inferred}, 1);
    REQUIRE_FALSE(model.has_value());
    CHECK(model.error().code == Code::ModelInferredRejected);
    CHECK(h.knowledge.query(h.mine(h.other_root), kOther, {}, AsOf{.valid_at = 20, .known_at = 20})->empty());
}

TEST_CASE("an exported scope round-trips into another scope") {
    Harness h;
    h.know(claim(1));
    h.know(claim(2, {ClaimId{1}}));
    auto out = h.export_scope(kScope, kScope);
    REQUIRE(out.has_value());
    std::vector<Claim> bundle;
    for (const Claim& c : *out) {
        std::vector<ClaimId> ev;
        for (const ClaimId e : c.provenance.evidence_claims) {
            ev.push_back(ClaimId{e.v + 100});
        }
        bundle.push_back(renumbered(c, c.id.v + 100, ev));
    }
    REQUIRE(h.import_into(kOther, bundle, bundle.size()).has_value());
    CHECK(h.knowledge.query(h.mine(h.other_root), kOther, {}, AsOf{.valid_at = 20, .known_at = 20})->size() == 2);
}

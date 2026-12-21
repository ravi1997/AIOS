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
        root = create(kScope, parent, 2);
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

    std::expected<Authorized<StepSpec>, Denial> authorize(EffectSet effects, const CapSet& caps,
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
};

}  // namespace

TEST_CASE("a scope with a Claim limit refuses asserts past it, and retracting frees room") {
    Harness h;
    h.know(claim(1));
    h.know(claim(2));
    auto full = h.try_know(claim(3));
    REQUIRE_FALSE(full.has_value());
    CHECK(full.error().code == Code::QuotaExceeded);
    // Retraction is always allowed, and the retracted Claim no longer counts.
    REQUIRE(h.retract(1, 901).has_value());
    Claim later = claim(3);
    later.recorded_at = 30;  // the log is append-only in record time
    CHECK(h.try_know(later).has_value());
}

TEST_CASE("promote counts against the limit too") {
    Harness h;
    h.know(claim(1));
    h.know(claim(2));
    auto p = h.promote(claim(50), 3);
    REQUIRE_FALSE(p.has_value());
    CHECK(p.error().code == Code::QuotaExceeded);
}

TEST_CASE("list_scopes shows each scope's believed Claim count and limit") {
    Harness h;
    h.know(claim(1));
    h.know(claim(5), kOther);
    h.know(claim(6), kOther);
    CapSet both = h.mine(h.root);
    both.add(h.other_root);
    const auto scopes = h.knowledge.list_scopes(both);
    REQUIRE(scopes.size() == 2);
    CHECK(scopes[0].scope == kScope);
    CHECK(scopes[0].claims == 1);
    CHECK(scopes[0].limit == std::optional<std::size_t>{2});
    CHECK(scopes[1].claims == 2);
    CHECK(scopes[1].limit == std::nullopt);
}

TEST_CASE("scope_of names a Claim's scope, believed or retracted, only to a caller who can read it (M2.135)") {
    Harness h;
    h.know(claim(1));
    h.know(claim(2), kOther);
    CHECK(h.knowledge.scope_of(h.mine(h.root), ClaimId{1}) == kScope);
    CHECK_FALSE(h.knowledge.scope_of(h.mine(h.root), ClaimId{2}).has_value());  // no Read on kOther
    CHECK(h.knowledge.scope_of(h.mine(h.other_root), ClaimId{2}) == kOther);
    CHECK_FALSE(h.knowledge.scope_of(h.mine(h.root), ClaimId{99}).has_value());
    REQUIRE(h.retract(1, 11).has_value());
    CHECK(h.knowledge.scope_of(h.mine(h.root), ClaimId{1}) == kScope);  // still named once retracted
    CHECK_FALSE(h.knowledge.believed(h.mine(h.root), ClaimId{1}).has_value());
}

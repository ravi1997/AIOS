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

    std::expected<void, KnowledgeError> promote(const Claim& source, std::uint64_t id, ObjectId scope = kScope) {
        auto auth = authorize({effect("knowledge.promote", Operation::Create, scope,
                                      KnowledgeService::promote_payload(source.id, ClaimId{id}))},
                              mine(scope == kScope ? root : other_root));
        REQUIRE(auth.has_value());
        return knowledge.promote(*auth, source, ClaimId{id}, 20);
    }
};

std::vector<std::uint64_t> ids(const std::vector<Promotion>& promotions) {
    std::vector<std::uint64_t> out;
    for (const Promotion& p : promotions) {
        out.push_back(p.claim.id.v);
    }
    return out;
}

}  // namespace

TEST_CASE("promoted_from lists the believed Claims promoted from a source, in scopes the caller can read") {
    Harness h;
    const Claim memory = claim(50);
    REQUIRE(h.promote(memory, 3).has_value());
    REQUIRE(h.promote(memory, 4, kOther).has_value());
    REQUIRE(h.promote(claim(51), 5).has_value());

    CapSet both = h.mine(h.root);
    both.add(h.other_root);
    CHECK(ids(h.knowledge.promoted_from(both, ClaimId{50})) == std::vector<std::uint64_t>{3, 4});
    CHECK(ids(h.knowledge.promoted_from(h.mine(h.root), ClaimId{50})) == std::vector<std::uint64_t>{3});
    CHECK(h.knowledge.promoted_from(CapSet{}, ClaimId{50}).empty());
    CHECK(ids(h.knowledge.promoted_from(both, ClaimId{51})) == std::vector<std::uint64_t>{5});
    CHECK(h.knowledge.promoted_from(both, ClaimId{52}).empty());
    const auto scoped = h.knowledge.promoted_from(both, ClaimId{50});
    REQUIRE(scoped.size() == 2);
    CHECK(scoped[0].scope == kScope);
    CHECK(scoped[1].scope == kOther);
    CHECK(scoped[1].claim.provenance.evidence_claims.front() == ClaimId{50});
    // A Claim derived from a promotion is not itself a promotion of the source.
    Claim derived = claim(6, {ClaimId{4}});
    derived.recorded_at = 30;
    h.know(derived, kOther);
    CHECK(ids(h.knowledge.promoted_from(both, ClaimId{50})) == std::vector<std::uint64_t>{3, 4});
}

TEST_CASE("a retracted promotion is no longer listed, and a refused promote is never indexed") {
    Harness h;
    const Claim memory = claim(50);
    REQUIRE(h.promote(memory, 3).has_value());
    REQUIRE(h.retract(3, 901).has_value());
    CHECK(h.knowledge.promoted_from(h.mine(h.root), ClaimId{50}).empty());

    for (const std::uint64_t id : {1U, 2U}) {
        Claim c = claim(id);
        c.recorded_at = 30;  // the log is append-only in record time
        h.know(c);
    }
    auto full = h.promote(memory, 7);  // kScope holds its limit of two
    REQUIRE_FALSE(full.has_value());
    CHECK(h.knowledge.promoted_from(h.mine(h.root), ClaimId{50}).empty());
}

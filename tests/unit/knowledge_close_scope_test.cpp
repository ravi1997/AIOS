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
constexpr AsOf kNow{.valid_at = 20, .known_at = 20};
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

    Cap create(ObjectId scope, const CapSet& parent) {
        auto auth = authorize(
            {effect("knowledge.create_scope", Operation::Create, kParent, KnowledgeService::scope_payload(scope))},
            parent);
        REQUIRE(auth.has_value());
        auto cap = knowledge.create_scope(*auth, table, scope);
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

    void know(const Claim& c, ObjectId scope = kScope) {
        auto auth =
            authorize({effect("knowledge.assert", Operation::Create, scope, KnowledgeService::payload_for(c.id))},
                      mine(scope == kScope ? root : other_root));
        REQUIRE(auth.has_value());
        REQUIRE(knowledge.assert_claim(*auth, c).has_value());
    }

    /// A Step closing kScope that retracts `targets`, the retractions numbered from 900.
    std::expected<void, KnowledgeError> close(const std::vector<std::uint64_t>& targets, bool approve = true) {
        std::vector<Effect> effects{effect("knowledge.close_scope", Operation::Write, kScope,
                                           KnowledgeService::close_payload(kScope), Reversibility::Irreversible)};
        std::vector<ScopeRetraction> plan;
        for (const std::uint64_t t : targets) {
            effects.push_back(
                effect("knowledge.retract", Operation::Write, kScope, KnowledgeService::payload_for(ClaimId{t})));
            plan.push_back(ScopeRetraction{ClaimId{t}, ClaimId{900 + t}});
        }
        auto auth = authorize(std::move(effects), mine(root),
                              approve ? std::optional{UserApproval{StepId{1}, kUser}} : std::nullopt);
        if (!auth) {
            return std::unexpected(KnowledgeError{Code::NotAuthorized, std::nullopt});
        }
        return knowledge.close_scope(*auth, table, kScope, plan, 20);
    }
};

}  // namespace

TEST_CASE("closing a scope retracts every believed Claim in it and revokes its root") {
    Harness h;
    h.know(claim(1));
    h.know(claim(2, {ClaimId{1}}));  // cites a Claim in the same scope: retracted together
    const auto reader = h.table.derive(h.root, Rights::Read);
    REQUIRE(reader.has_value());

    REQUIRE(h.close({1, 2}).has_value());
    CHECK_FALSE(h.table.live(h.root));
    CHECK_FALSE(h.table.live(*reader));
    // The history stays: the Claims are superseded, each by its own retraction.
    CHECK(h.knowledge.size() == 4);
    CapSet fresh;
    fresh.add(*h.table.mint_root(kUser, kScope, Rights::Read | Rights::Create));
    CHECK(h.knowledge.query(fresh, kScope, {}, kNow)->empty());
    CHECK(h.knowledge.query(fresh, kScope, {}, AsOf{.valid_at = 10, .known_at = 10})->size() == 2);
}

TEST_CASE("a closed scope takes no new Claims, even under a capability minted later") {
    Harness h;
    h.know(claim(1));
    REQUIRE(h.close({1}).has_value());
    CapSet fresh;
    fresh.add(*h.table.mint_root(kUser, kScope, Rights::Create));
    auto auth = h.authorize(
        {Harness::effect("knowledge.assert", Operation::Create, kScope, KnowledgeService::payload_for(ClaimId{5}))},
        fresh);
    REQUIRE(auth.has_value());
    auto r = h.knowledge.assert_claim(*auth, claim(5));
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().code == Code::ScopeClosed);
}

TEST_CASE("closing is refused while a Claim in another scope cites one of its Claims") {
    Harness h;
    h.know(claim(1));
    h.know(claim(2, {ClaimId{1}}), kOther);
    auto r = h.close({1});
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().code == Code::DependentsLive);
    CHECK(r.error().conflict == ClaimId{2});
    CHECK(h.table.live(h.root));
    CHECK(h.knowledge.query(h.mine(h.root), kScope, {}, kNow)->size() == 1);
}

TEST_CASE("the Step must retract exactly the scope's believed Claims, each as its own effect") {
    Harness h;
    h.know(claim(1));
    h.know(claim(2));
    auto partial = h.close({1});
    REQUIRE_FALSE(partial.has_value());
    CHECK(partial.error().code == Code::RetractionsMismatch);
    CHECK(h.table.live(h.root));
    CHECK(h.knowledge.size() == 2);
}

TEST_CASE("closing needs the user's approval, because revoking the root cannot be undone") {
    Harness h;
    h.know(claim(1));
    CHECK_FALSE(h.close({1}, false).has_value());
    CHECK(h.table.live(h.root));
    CHECK(h.contracts.find("knowledge.close_scope") != nullptr);
}

TEST_CASE("an empty scope closes with no retractions; a scope closes once") {
    Harness h;
    REQUIRE(h.close({}).has_value());
    CHECK_FALSE(h.table.live(h.root));
    auto again = h.close({});
    CHECK_FALSE(again.has_value());
}

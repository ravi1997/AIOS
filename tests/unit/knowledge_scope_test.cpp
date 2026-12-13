#include <optional>
#include <string>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr ObjectId kParent{7};
constexpr ObjectId kNew{70};
constexpr PrincipalId kUser{1};
constexpr PrincipalId kAgent{9};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};
using Code = KnowledgeError::Code;

ContractRegistry registry() {
    ContractRegistry r = ContractRegistry::builtin();
    REQUIRE(KnowledgeService::register_contracts(r));
    return r;
}

struct Harness {
    ContractRegistry contracts = registry();
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};

    CapSet held(Rights r, ObjectId target = kParent) {
        CapSet set;
        set.add(*table.mint_root(kUser, target, r));
        return set;
    }

    std::expected<Authorized<StepSpec>, Denial> authorize(const ContractId& contract, Operation op, ObjectId target,
                                                          const std::string& payload, const CapSet& caps) {
        const Effect e{op, target, ContentRef::of(payload), Reversibility::Reversible, kTrusted, contract};
        const StepSpec spec{StepId{1}, StepName{contract.view()}, {e}, Budget{1, 0, 0}};
        return gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, caps, kPlenty);
    }

    std::expected<Cap, KnowledgeError> create(ObjectId scope, const CapSet& caps) {
        auto auth = authorize("knowledge.create_scope", Operation::Create, kParent,
                              KnowledgeService::scope_payload(scope), caps);
        REQUIRE(auth.has_value());
        return knowledge.create_scope(*auth, table, scope);
    }
};

Claim claim(std::uint64_t id) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{100};
    c.predicate = "colour";
    c.object = "red";
    c.recorded_at = 10;
    c.status = EpistemicStatus::Observed;
    c.label = kTrusted;
    return c;
}

}  // namespace

TEST_CASE("creating a scope under a parent mints the creator a root capability on it") {
    Harness h;
    CHECK(h.contracts.find("knowledge.create_scope") != nullptr);
    auto root = h.create(kNew, h.held(Rights::Create));
    REQUIRE(root.has_value());
    CHECK(root->target == kNew);
    CHECK(h.table.live(*root));
    CHECK(h.table.root_of(*root) == kUser);
    CHECK(includes(root->rights, Rights::Read | Rights::Write | Rights::Create | Rights::Delegate));

    // The new root capability alone authorises writes into the scope.
    CapSet mine;
    mine.add(*root);
    const Claim c = claim(1);
    auto auth = h.authorize("knowledge.assert", Operation::Create, kNew, KnowledgeService::payload_for(c.id), mine);
    REQUIRE(auth.has_value());
    REQUIRE(h.knowledge.assert_claim(*auth, c).has_value());
    CHECK(h.knowledge.query(mine, kNew, {}, AsOf{.valid_at = 10, .known_at = 10})->size() == 1);
    // ...and nothing on the parent reads the child.
    CHECK(h.knowledge.query(h.held(Rights::Read), kNew, {}, AsOf{.valid_at = 10, .known_at = 10}).error().code ==
          Code::MissingCapability);
}

TEST_CASE("delegating a scope attenuates its root, and revoking the root revokes the delegation") {
    Harness h;
    auto root = h.create(kNew, h.held(Rights::Create));
    REQUIRE(root.has_value());
    auto reader = h.table.derive(*root, Rights::Read, kAgent);
    REQUIRE(reader.has_value());
    CapSet agent;
    agent.add(*reader);
    const AsOf now{.valid_at = 10, .known_at = 10};
    CHECK(h.knowledge.query(agent, kNew, {}, now).has_value());
    // A Read-only delegate cannot delegate further.
    CHECK_FALSE(h.table.derive(*reader, Rights::Read).has_value());
    h.table.revoke(root->id);
    CHECK(h.knowledge.query(agent, kNew, {}, now).error().code == Code::MissingCapability);
}

TEST_CASE("a scope is created once, only where the Governor authorised it, and only in the service's own table") {
    Harness h;
    REQUIRE(h.create(kNew, h.held(Rights::Create)).has_value());
    CHECK(h.create(kNew, h.held(Rights::Create)).error().code == Code::ScopeExists);
    // A scope that already holds Claims cannot be re-created under a new root.
    const Claim c = claim(1);
    auto a = h.authorize("knowledge.assert", Operation::Create, ObjectId{71}, KnowledgeService::payload_for(c.id),
                         h.held(Rights::Create, ObjectId{71}));
    REQUIRE(a.has_value());
    REQUIRE(h.knowledge.assert_claim(*a, c).has_value());
    CHECK(h.create(ObjectId{71}, h.held(Rights::Create)).error().code == Code::ScopeExists);

    // The authorisation names one scope.
    auto auth = h.authorize("knowledge.create_scope", Operation::Create, kParent,
                            KnowledgeService::scope_payload(ObjectId{72}), h.held(Rights::Create));
    REQUIRE(auth.has_value());
    CHECK(h.knowledge.create_scope(*auth, h.table, ObjectId{73}).error().code == Code::NotAuthorized);
    // Minting in some other table would hand out authority this service never checks.
    CapTable other;
    CHECK(h.knowledge.create_scope(*auth, other, ObjectId{72}).error().code == Code::NotAuthorized);
    CHECK(h.knowledge.create_scope(*auth, h.table, ObjectId{72}).has_value());
}

TEST_CASE("creating a scope needs Create on the parent, rechecked when it runs") {
    Harness h;
    CHECK_FALSE(h.authorize("knowledge.create_scope", Operation::Create, kParent, KnowledgeService::scope_payload(kNew),
                            h.held(Rights::Read))
                    .has_value());
    const CapSet caps = h.held(Rights::Create);
    auto auth =
        h.authorize("knowledge.create_scope", Operation::Create, kParent, KnowledgeService::scope_payload(kNew), caps);
    REQUIRE(auth.has_value());
    h.table.revoke(caps.caps()[0].id);
    CHECK(h.knowledge.create_scope(*auth, h.table, kNew).error().code == Code::MissingCapability);
}

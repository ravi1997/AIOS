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
constexpr ObjectId kNewParent{8};
constexpr ObjectId kChild{72};
constexpr PrincipalId kUser{1};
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
    Cap root;
    Cap other_root;

    Harness() {
        CapSet parent;
        parent.add(*table.mint_root(kUser, kParent, Rights::Create));
        parent.add(*table.mint_root(kUser, kNewParent, Rights::Create));
        root = create(kScope, parent);
        other_root = create(kOther, parent);
    }

    Cap create(ObjectId scope, const CapSet& parent, ObjectId under = kParent) {
        auto auth = authorize(
            {effect("knowledge.create_scope", Operation::Create, under, KnowledgeService::scope_payload(scope))},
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

    /// A Step that moves `scope` under `to`: knowledge.move_scope on the scope (Delegate) and
    /// knowledge.adopt_scope on the new parent (Create), both naming the move.
    std::expected<void, KnowledgeError> move(ObjectId scope, ObjectId to, const CapSet& caps) {
        const std::string payload = KnowledgeService::move_payload(scope, to);
        auto auth = authorize({effect("knowledge.move_scope", Operation::Write, scope, payload),
                               effect("knowledge.adopt_scope", Operation::Create, to, payload)},
                              caps);
        REQUIRE(auth.has_value());
        return knowledge.move_scope(*auth, scope, to);
    }

    CapSet with_new_parent(const Cap& scope_cap) {
        CapSet set = mine(scope_cap);
        set.add(*table.mint_root(kUser, kNewParent, Rights::Create));
        return set;
    }

    ObjectId parent_of(ObjectId scope) {
        CapSet all = mine(root);
        all.add(other_root);
        for (const ScopeEntry& e : knowledge.list_scopes(all)) {
            if (e.scope == scope) {
                return e.parent;
            }
        }
        return ObjectId{0};
    }
};

}  // namespace

TEST_CASE("move_scope re-parents a scope and list_scopes shows the new parent") {
    Harness h;
    REQUIRE(h.move(kScope, kNewParent, h.with_new_parent(h.root)).has_value());
    CHECK(h.parent_of(kScope) == kNewParent);
    CHECK(h.parent_of(kOther) == kParent);
}

TEST_CASE("move_scope needs Delegate on the scope and Create on the new parent") {
    Harness h;
    // A scope capability without Delegate cannot authorise the move.
    const Cap read_write = *h.table.derive(h.root, Rights::Read | Rights::Write | Rights::Create);
    const std::string payload = KnowledgeService::move_payload(kScope, kNewParent);
    CapSet weak = h.mine(read_write);
    weak.add(*h.table.mint_root(kUser, kNewParent, Rights::Create));
    CHECK_FALSE(h.authorize({Harness::effect("knowledge.move_scope", Operation::Write, kScope, payload),
                             Harness::effect("knowledge.adopt_scope", Operation::Create, kNewParent, payload)},
                            weak)
                    .has_value());
    // Without the adopt effect on the new parent, the service refuses.
    auto alone =
        h.authorize({Harness::effect("knowledge.move_scope", Operation::Write, kScope, payload)}, h.mine(h.root));
    REQUIRE(alone.has_value());
    CHECK(h.knowledge.move_scope(*alone, kScope, kNewParent).error().code == Code::NotAuthorized);
    CHECK(h.parent_of(kScope) == kParent);
}

TEST_CASE("move_scope refuses unknown scopes and cycles, and an authorisation moves once") {
    Harness h;
    const Cap child = h.create(kChild, h.mine(h.root), kScope);  // kChild lives under kScope
    const Cap stray = *h.table.mint_root(kUser, ObjectId{99}, Rights::Delegate | Rights::Write);
    CHECK(h.move(ObjectId{99}, kNewParent, h.with_new_parent(stray)).error().code == Code::UnknownScope);

    // kScope under its own child, or under itself, would make a cycle.
    CapSet cycle = h.mine(h.root);
    cycle.add(child);
    CHECK(h.move(kScope, kChild, cycle).error().code == Code::ScopeCycle);
    CHECK(h.move(kScope, kScope, h.mine(h.root)).error().code == Code::ScopeCycle);
    CHECK(h.parent_of(kScope) == kParent);

    const std::string ok = KnowledgeService::move_payload(kOther, kNewParent);
    auto once = h.authorize({Harness::effect("knowledge.move_scope", Operation::Write, kOther, ok),
                             Harness::effect("knowledge.adopt_scope", Operation::Create, kNewParent, ok)},
                            h.with_new_parent(h.other_root));
    REQUIRE(once.has_value());
    REQUIRE(h.knowledge.move_scope(*once, kOther, kNewParent).has_value());
    CHECK(h.knowledge.move_scope(*once, kOther, kNewParent).error().code == Code::AlreadyApplied);
}

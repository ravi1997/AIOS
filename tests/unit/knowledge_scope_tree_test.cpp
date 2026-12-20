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
constexpr ObjectId kGrandchild{73};
constexpr ObjectId kSibling{74};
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

    std::expected<Authorized<StepSpec>, Denial> authorize(EffectSet effects, const CapSet& caps,
                                                          std::optional<UserApproval> approval = std::nullopt) {
        const StepSpec spec{StepId{1}, StepName{"step"}, effects, Budget{1, 0, 0}};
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

    void know(std::uint64_t id, ObjectId scope, Instant at, const Cap& cap) {
        Claim c{};
        c.id = ClaimId{id};
        c.subject = ObjectId{100 + id};
        c.predicate = "works_at";
        c.object = "acme";
        c.recorded_at = at;
        c.status = EpistemicStatus::UserAsserted;
        auto auth = authorize(
            {effect("knowledge.assert", Operation::Create, scope, KnowledgeService::payload_for(c.id))}, mine(cap));
        REQUIRE(auth.has_value());
        REQUIRE(knowledge.assert_claim(*auth, c).has_value());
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

std::vector<std::uint64_t> ids(const std::vector<ScopeEntry>& entries) {
    std::vector<std::uint64_t> out;
    for (const ScopeEntry& e : entries) {
        out.push_back(e.scope.v);
    }
    return out;
}

}  // namespace

TEST_CASE("list_scopes under a scope gives its readable descendants in tree order") {
    Harness h;
    // kScope -> kSibling, kChild -> kGrandchild; kOther is not under kScope.
    const Cap child = h.create(kChild, h.mine(h.root), kScope);
    const Cap sibling = h.create(kSibling, h.mine(h.root), kScope);
    const Cap grandchild = h.create(kGrandchild, h.mine(child), kChild);

    CapSet all = h.mine(h.root);
    all.add(child);
    all.add(sibling);
    all.add(grandchild);
    all.add(h.other_root);
    // Pre-order, children by id: kChild (72) and its kGrandchild (73), then kSibling (74).
    CHECK(ids(h.knowledge.list_scopes(all, kScope)) == std::vector<std::uint64_t>{72, 73, 74});
    CHECK(ids(h.knowledge.list_scopes(all, kChild)) == std::vector<std::uint64_t>{73});
    CHECK(h.knowledge.list_scopes(all, kGrandchild).empty());
    CHECK(ids(h.knowledge.list_scopes(all, kParent)) == std::vector<std::uint64_t>{70, 72, 73, 74, 71});

    // A scope the caller cannot read is left out, but its readable descendants are still listed.
    CapSet some = h.mine(h.root);
    some.add(grandchild);
    some.add(sibling);
    CHECK(ids(h.knowledge.list_scopes(some, kScope)) == std::vector<std::uint64_t>{73, 74});
    CHECK(h.knowledge.list_scopes(some, ObjectId{999}).empty());
}

TEST_CASE("a moved scope takes its subtree with it") {
    Harness h;
    const Cap child = h.create(kChild, h.mine(h.root), kScope);
    const Cap grandchild = h.create(kGrandchild, h.mine(child), kChild);
    REQUIRE(h.move(kChild, kOther,
                   [&] {
                       CapSet s = h.mine(child);
                       s.add(*h.table.mint_root(kUser, kOther, Rights::Create));
                       return s;
                   }())
                .has_value());
    CapSet all = h.mine(h.root);
    all.add(child);
    all.add(grandchild);
    all.add(h.other_root);
    CHECK(h.knowledge.list_scopes(all, kScope).empty());
    CHECK(ids(h.knowledge.list_scopes(all, kOther)) == std::vector<std::uint64_t>{72, 73});
}

TEST_CASE("scope_activity_tree gives the latest activity over a scope and the scopes under it (M2.98)") {
    Harness h;
    Instant clock = 0;
    h.knowledge.set_read_clock([&clock] { return clock; });
    const Cap child = h.create(kChild, h.mine(h.root), kScope);
    const Cap grandchild = h.create(kGrandchild, h.mine(child), kChild);
    h.know(1, kScope, 10, h.root);
    h.know(2, kGrandchild, 30, grandchild);
    h.know(3, kOther, 50, h.other_root);  // not under kScope
    clock = 40;
    REQUIRE(h.knowledge.query(h.mine(child), kChild, Pattern{}, AsOf{100, 100}).has_value());

    CapSet all = h.mine(h.root);
    all.add(child);
    all.add(grandchild);
    auto tree = h.knowledge.scope_activity_tree(all, kScope);
    REQUIRE(tree.has_value());
    CHECK(tree->last_assert == Instant{30});
    CHECK(tree->last_read == Instant{40});
    CHECK_FALSE(tree->last_retraction.has_value());

    // Scopes the caller cannot read are left out, as in list_scopes.
    CapSet root_only = h.mine(h.root);
    root_only.add(child);
    tree = h.knowledge.scope_activity_tree(root_only, kScope);
    REQUIRE(tree.has_value());
    CHECK(tree->last_assert == Instant{10});
    CHECK(tree->last_read == Instant{40});

    CHECK(h.knowledge.scope_activity_tree(h.mine(child), kScope).error().code == Code::MissingCapability);
    CHECK(h.knowledge.scope_activity_tree(all, ObjectId{999}).error().code == Code::UnknownScope);
}

TEST_CASE("create_scope refuses to make an ancestor a scope under its own descendant") {
    Harness h;
    const Cap child = h.create(kChild, h.mine(h.root), kScope);  // kParent > kScope > kChild
    // kParent is only an outside object so far; making it a scope under kChild would close a loop.
    auto auth = h.authorize({Harness::effect("knowledge.create_scope", Operation::Create, kChild,
                                             KnowledgeService::scope_payload(kParent))},
                            h.mine(child));
    REQUIRE(auth.has_value());
    CHECK(h.knowledge.create_scope(*auth, h.table, kParent).error().code == Code::ScopeCycle);
    // The tree walk still ends and lists the tree as it was.
    CHECK(ids(h.knowledge.list_scopes(h.mine(h.root), kParent)) == std::vector<std::uint64_t>{70});
}

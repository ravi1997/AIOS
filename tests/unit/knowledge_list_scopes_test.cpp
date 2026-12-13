#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr ObjectId kParent{7};
constexpr PrincipalId kUser{1};
constexpr PrincipalId kAgent{9};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

struct Harness {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(KnowledgeService::register_contracts(r));
        return r;
    }();
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};
    CapSet parent_caps = [this] {
        CapSet s;
        s.add(*table.mint_root(kUser, kParent, Rights::Create));
        return s;
    }();

    Cap create(ObjectId scope) {
        const Effect e{Operation::Create,         kParent,  ContentRef::of(KnowledgeService::scope_payload(scope)),
                       Reversibility::Reversible, kTrusted, "knowledge.create_scope"};
        const StepSpec spec{StepId{1}, "create", {e}, Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, parent_caps, kPlenty);
        REQUIRE(auth.has_value());
        auto root = knowledge.create_scope(*auth, table, scope);
        REQUIRE(root.has_value());
        return *root;
    }
};

}  // namespace

TEST_CASE("list_scopes shows only the created scopes the caller can read, with their parents") {
    Harness h;
    const Cap a = h.create(ObjectId{70});
    const Cap b = h.create(ObjectId{71});
    h.create(ObjectId{72});

    CapSet mine;
    mine.add(a);
    mine.add(*h.table.derive(b, Rights::Read, kAgent));
    mine.add(*h.table.derive(b, Rights::Write, kAgent));  // listed once
    const std::vector<ScopeEntry> seen = h.knowledge.list_scopes(mine);
    REQUIRE(seen.size() == 2);
    CHECK(seen[0].scope == ObjectId{70});
    CHECK(seen[0].parent == kParent);
    CHECK(seen[1].scope == ObjectId{71});

    // Write without Read, or a revoked root, shows nothing.
    CapSet write_only;
    write_only.add(*h.table.derive(a, Rights::Write));
    CHECK(h.knowledge.list_scopes(write_only).empty());
    h.table.revoke(b.id);
    CHECK(h.knowledge.list_scopes(mine).size() == 1);
    CHECK(h.knowledge.list_scopes(CapSet{}).empty());
}

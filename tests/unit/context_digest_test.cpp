#include <algorithm>
#include <functional>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/context.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/memory.hpp"
#include "aios/services/vector_index.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kScope{7};
constexpr ObjectId kSpace{100};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

Claim claim(std::uint64_t id, std::string object, Instant at) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{id};
    c.predicate = "about";
    c.object = std::move(object);
    c.recorded_at = at;
    return c;
}

CapTable& table() {
    static CapTable t;
    return t;
}

CapSet held(ObjectId target, Rights r) {
    CapSet set;
    set.add(*table().mint_root(kAlice, target, r));
    return set;
}

struct Harness {
    HashingEmbedder embedder{256};
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(KnowledgeService::register_contracts(r));
        REQUIRE(MemoryService::register_contracts(r));
        return r;
    }();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table(), audit};
    KnowledgeService knowledge{gov, table(), embedder};
    MemoryService memory{audit, gov, table(), aios::test::kMemorySecret};
    ContextService context{knowledge, memory, embedder};

    Harness() { REQUIRE(memory.open_space(kSpace, kAlice)); }

    void write(const ContractId& contract, Operation op, ClaimId arg, ObjectId scope, Rights r,
               const std::function<void(const Authorized<StepSpec>&)>& apply) {
        const StepSpec spec{StepId{arg.v},
                            StepName{contract.view()},
                            {Effect{op, scope, ContentRef::of(KnowledgeService::payload_for(arg)),
                                    Reversibility::Reversible, kTrusted, contract}},
                            Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held(scope, r), kPlenty);
        REQUIRE(auth.has_value());
        apply(*auth);
    }

    void know(const Claim& c) {
        write("knowledge.assert", Operation::Create, c.id, kScope, Rights::Create,
              [&](const Authorized<StepSpec>& a) { REQUIRE(knowledge.assert_claim(a, c).has_value()); });
    }

    void remember(Claim c, ObjectId space = kSpace) {
        c.valid_from = c.recorded_at;
        c.status = EpistemicStatus::UserAsserted;
        const StepSpec spec{StepId{c.id.v},
                            StepName{"memory.record"},
                            {Effect{Operation::Create, space, ContentRef::of(MemoryService::payload_for(c.id)),
                                    Reversibility::Reversible, kTrusted, "memory.record"}},
                            Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}},
                                  held(space, Rights::Create), kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "episode").has_value());
    }

    std::vector<std::uint64_t> assemble(const ContextQuery& q, const CapSet& caps) {
        auto view = context.assemble(caps, GoalId{1}, StepId{1}, q);
        REQUIRE(view.has_value());
        std::vector<std::uint64_t> out;
        for (const Claim& c : context.view(*view)->claims()) {
            out.push_back(c.id.v);
        }
        return out;
    }
};

ContextQuery query() {
    ContextQuery q;
    q.memory_spaces = {kSpace};
    q.now = 10;
    q.budget = kPlenty;
    return q;
}

}  // namespace

TEST_CASE("a view's digest covers its Claims and costs, and is the same when the view is rebuilt") {
    Harness a;
    Harness b;
    for (Harness* h : {&a, &b}) {
        h->remember(claim(1, "tea", 1));
        h->remember(claim(2, "coffee", 2));
    }
    const ContextQuery q = query();
    auto va = a.context.assemble(held(kSpace, Rights::Read), GoalId{1}, StepId{1}, q);
    auto vb = b.context.assemble(held(kSpace, Rights::Read), GoalId{1}, StepId{1}, q);
    REQUIRE(va.has_value());
    REQUIRE(vb.has_value());
    REQUIRE(a.context.digest(*va).has_value());
    CHECK(a.context.digest(*va) == b.context.digest(*vb));

    // A different selection has a different digest.
    ContextQuery narrow = q;
    narrow.only = {ClaimId{1}};
    auto vn = a.context.assemble(held(kSpace, Rights::Read), GoalId{1}, StepId{2}, narrow);
    REQUIRE(vn.has_value());
    CHECK(a.context.digest(*vn) != a.context.digest(*va));
    CHECK(a.context.digest(*vn) ==
          ContextService::digest_of(a.context.view(*vn)->claims(), std::vector<ContextCost>{ContextService::cost(
                                                                       a.context.view(*vn)->claims().front())}));
    REQUIRE(a.context.release(*vn));
    CHECK_FALSE(a.context.digest(*vn).has_value());
}

TEST_CASE("with an audit log, each assembled view is recorded with its digest, goal and step") {
    Harness h;
    h.remember(claim(1, "tea", 1));
    AuditLog log;
    h.context.record_to(log);
    auto v = h.context.assemble(held(kSpace, Rights::Read), GoalId{7}, StepId{3}, query());
    REQUIRE(v.has_value());
    REQUIRE(log.entries().size() == 1);
    const AuditRecord& r = log.entries().back();
    CHECK(r.contract.view() == "context.assemble");
    CHECK(r.goal == GoalId{7});
    CHECK(r.step == StepId{3});
    CHECK(r.verdict == Verdict::Committed);
    CHECK(r.args == *h.context.digest(*v));
}

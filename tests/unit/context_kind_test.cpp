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

    void remember(Claim c, ObjectId space = kSpace, const char* kind = "episode") {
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
        REQUIRE(memory.record(*auth, c, kind).has_value());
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

TEST_CASE("memory_kinds limits a view to Memory records of those kinds") {
    Harness h;
    h.remember(claim(1, "tea", 1), kSpace, "episode");
    h.remember(claim(2, "likes tea", 2), kSpace, "preference");
    h.remember(claim(3, "coffee", 3), kSpace, "episode");
    const CapSet caps = held(kSpace, Rights::Read);

    ContextQuery q = query();
    CHECK(h.assemble(q, caps) == std::vector<std::uint64_t>{3, 2, 1});  // newest first
    q.memory_kinds = {"preference"};
    CHECK(h.assemble(q, caps) == std::vector<std::uint64_t>{2});
    q.memory_kinds = {"episode", "preference"};
    CHECK(h.assemble(q, caps).size() == 3);
    q.memory_kinds = {"nothing"};
    CHECK(h.assemble(q, caps).empty());
}

TEST_CASE("memory.recall filters by kind before copying, and the kind filter leaves Knowledge alone") {
    Harness h;
    h.remember(claim(1, "tea", 1), kSpace, "episode");
    h.remember(claim(2, "likes tea", 2), kSpace, "preference");
    const std::vector<std::string> kinds{"episode"};
    auto got = h.memory.recall(held(kSpace, Rights::Read), kSpace, Pattern{}, 10, {}, kinds);
    REQUIRE(got.has_value());
    REQUIRE(got->size() == 1);
    CHECK(got->front().id == ClaimId{1});

    h.know(claim(5, "the sky", 1));
    ContextQuery q = query();
    q.knowledge_scopes = {kScope};
    q.memory_kinds = {"preference"};
    CapSet both = held(kSpace, Rights::Read);
    both.add(*table().mint_root(kAlice, kScope, Rights::Read));
    CHECK(h.assemble(q, both) == std::vector<std::uint64_t>{2, 5});
}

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

CapSet both() {
    CapSet set = held(kSpace, Rights::Read);
    set.add(*table().mint_root(kAlice, kScope, Rights::Read));
    return set;
}

ContextQuery query() {
    ContextQuery q;
    q.memory_spaces = {kSpace};
    q.now = 10;
    q.budget = kPlenty;
    return q;
}

}  // namespace

TEST_CASE("memory_top_k keeps each space's k records most similar to the query text") {
    Harness h;
    h.remember(claim(1, "sales report for march", 1));
    h.remember(claim(2, "cat pictures", 2));
    h.remember(claim(3, "march sales numbers", 3));
    h.remember(claim(4, "weather today", 4));

    ContextQuery q = query();
    q.semantic_text = "march sales";
    q.memory_top_k = 2;
    auto got = h.assemble(q, held(kSpace, Rights::Read));
    std::ranges::sort(got);
    CHECK(got == std::vector<std::uint64_t>{1, 3});
}

TEST_CASE("memory_top_k caps memory only; knowledge scopes are not cut") {
    Harness h;
    h.know(claim(10, "cat pictures", 1));
    h.know(claim(11, "weather today", 2));
    h.remember(claim(1, "sales report for march", 1));
    h.remember(claim(2, "cat pictures", 2));

    ContextQuery q = query();
    q.knowledge_scopes = {kScope};
    q.semantic_text = "march sales";
    q.memory_top_k = 1;
    const auto got = h.assemble(q, both());
    CHECK(got.size() == 3);
    CHECK(got.front() == 1);
    CHECK(std::ranges::find(got, 2) == got.end());
}

TEST_CASE("without query text, memory_top_k keeps the k newest records, ties by id") {
    Harness h;
    h.remember(claim(1, "a", 1));
    h.remember(claim(2, "b", 3));
    h.remember(claim(3, "c", 3));
    h.remember(claim(4, "d", 2));

    ContextQuery q = query();
    q.memory_top_k = 2;
    CHECK(h.assemble(q, held(kSpace, Rights::Read)) == std::vector<std::uint64_t>{2, 3});
}

TEST_CASE("memory_top_k of zero keeps nothing from memory; unset keeps everything") {
    Harness h;
    h.remember(claim(1, "a", 1));
    h.remember(claim(2, "b", 2));
    ContextQuery q = query();
    CHECK(h.assemble(q, held(kSpace, Rights::Read)).size() == 2);
    q.memory_top_k = 0;
    CHECK(h.assemble(q, held(kSpace, Rights::Read)).empty());
}

#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/context.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/vector_index.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kScope{7};
constexpr ObjectId kOther{8};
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

    void know(const Claim& c, ObjectId scope = kScope) {
        write("knowledge.assert", Operation::Create, c.id, scope, Rights::Create,
              [&](const Authorized<StepSpec>& a) { REQUIRE(knowledge.assert_claim(a, c).has_value()); });
    }
};

std::vector<std::uint64_t> ids(const std::vector<Claim>& claims) {
    std::vector<std::uint64_t> out;
    for (const Claim& c : claims) {
        out.push_back(c.id.v);
    }
    return out;
}

}  // namespace

TEST_CASE("knowledge can be queried by meaning within a scope the caller may read") {
    Harness h;
    h.know(claim(1, "holiday photos from the beach", 1));
    h.know(claim(2, "quarterly sales report", 2));
    h.know(claim(3, "sales forecast", 3));
    h.know(claim(4, "secret sales numbers", 4), kOther);

    auto hits = h.knowledge.semantic_query(held(kScope, Rights::Read), kScope, "sales report", 2,
                                           AsOf{.valid_at = 10, .known_at = 10});
    REQUIRE(hits.has_value());
    CHECK(ids(*hits) == std::vector<std::uint64_t>{2, 3});

    CHECK(h.knowledge.semantic_query(held(kOther, Rights::Read), kScope, "sales", 2, AsOf{10, 10}).error().code ==
          KnowledgeError::Code::MissingCapability);
}

TEST_CASE("semantic query respects as-of: a retracted claim is not found now, but was before") {
    Harness h;
    h.know(claim(1, "kernel panic in driver", 1));
    h.write(
        "knowledge.retract", Operation::Write, ClaimId{1}, kScope, Rights::Write,
        [&](const Authorized<StepSpec>& a) { REQUIRE(h.knowledge.retract(a, ClaimId{1}, ClaimId{2}, 5).has_value()); });

    const CapSet r = held(kScope, Rights::Read);
    CHECK(h.knowledge.semantic_query(r, kScope, "kernel panic", 5, AsOf{.valid_at = 1, .known_at = 5})->empty());
    CHECK(ids(*h.knowledge.semantic_query(r, kScope, "kernel panic", 5, AsOf{.valid_at = 1, .known_at = 4})) ==
          std::vector<std::uint64_t>{1});
}

TEST_CASE("without an embedder, semantic query reports it instead of guessing") {
    AuditLog audit;
    const ContractRegistry contracts = ContractRegistry::builtin();
    Governor gov{Policy{}, contracts, table(), audit};
    KnowledgeService plain{gov, table()};
    CHECK(plain.semantic_query(held(kScope, Rights::Read), kScope, "x", 1, AsOf{}).error().code ==
          KnowledgeError::Code::NoEmbedder);
}

TEST_CASE("context.assemble ranks by similarity to the query text after relevance tags") {
    Harness h;
    h.know(claim(1, "sales report for march", 1));
    h.know(claim(3, "weather today", 2));
    h.know(claim(2, "cat pictures", 3));

    ContextQuery q;
    q.knowledge_scopes = {kScope};
    q.now = 10;
    q.budget = kPlenty;
    q.semantic_text = "march sales";
    auto view = h.context.assemble(held(kScope, Rights::Read), GoalId{1}, StepId{1}, q);
    REQUIRE(view.has_value());
    // Most similar first; the dissimilar rest by recency.
    CHECK(ids(std::vector<Claim>(h.context.view(*view)->claims().begin(), h.context.view(*view)->claims().end())) ==
          std::vector<std::uint64_t>{1, 2, 3});
}

TEST_CASE("giving Knowledge a different embedding model rebuilds the index from the log, losing nothing") {
    Harness h;
    h.know(claim(1, "holiday photos from the beach", 1));
    h.know(claim(2, "quarterly sales report", 2));
    h.know(claim(3, "sales forecast", 3));
    CHECK(h.knowledge.embedder_model() == h.embedder.model_hash());

    const HashingEmbedder same{256};
    CHECK_FALSE(h.knowledge.use_embedder(same));  // same model: the index stands

    const HashingEmbedder other{64};
    REQUIRE(other.model_hash() != h.embedder.model_hash());
    CHECK(h.knowledge.use_embedder(other));
    CHECK(h.knowledge.embedder_model() == other.model_hash());
    auto hits = h.knowledge.semantic_query(held(kScope, Rights::Read), kScope, "sales report", 3, AsOf{10, 10});
    REQUIRE(hits.has_value());
    CHECK(hits->size() == 3);  // every Claim was re-embedded
    CHECK(hits->front().id == ClaimId{2});
}

TEST_CASE("a Knowledge service started without an embedder can be given one later") {
    Harness h;
    KnowledgeService plain{h.gov, table()};
    const Claim c = claim(1, "quarterly sales report", 1);
    h.write("knowledge.assert", Operation::Create, c.id, kScope, Rights::Create,
            [&](const Authorized<StepSpec>& a) { REQUIRE(plain.assert_claim(a, c).has_value()); });
    CHECK(plain.embedder_model() == std::nullopt);
    CHECK(plain.semantic_query(held(kScope, Rights::Read), kScope, "sales", 1, AsOf{10, 10}).error().code ==
          KnowledgeError::Code::NoEmbedder);

    CHECK(plain.use_embedder(h.embedder));
    auto hits = plain.semantic_query(held(kScope, Rights::Read), kScope, "sales", 1, AsOf{10, 10});
    REQUIRE(hits.has_value());
    CHECK(ids(*hits) == std::vector<std::uint64_t>{1});
}

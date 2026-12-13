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

TEST_CASE("verify rebuilds the audited view and reports a match without making a view") {
    Harness h;
    h.remember(claim(1, "tea", 1));
    h.remember(claim(2, "coffee", 2));
    AuditLog log;
    h.context.record_to(log);
    auto v = h.context.assemble(held(kSpace, Rights::Read), GoalId{7}, StepId{3}, query());
    REQUIRE(v.has_value());
    REQUIRE(log.entries().size() == 1);
    const AuditRecord record = log.entries().back();
    const ContextCost charged_before = h.context.charged(GoalId{7});

    auto same = h.context.verify(held(kSpace, Rights::Read), record, query());
    REQUIRE(same.has_value());
    CHECK(*same);
    // Nothing was made, charged or audited by the check.
    CHECK(h.context.live_views() == 1);
    CHECK(h.context.charged(GoalId{7}).bytes == charged_before.bytes);
    CHECK(log.entries().size() == 1);
}

TEST_CASE("verify reports a mismatch when the sources changed since the view was recorded") {
    Harness h;
    h.remember(claim(1, "tea", 1));
    AuditLog log;
    h.context.record_to(log);
    REQUIRE(h.context.assemble(held(kSpace, Rights::Read), GoalId{7}, StepId{3}, query()).has_value());
    const AuditRecord record = log.entries().back();

    h.remember(claim(2, "coffee", 2));
    auto same = h.context.verify(held(kSpace, Rights::Read), record, query());
    REQUIRE(same.has_value());
    CHECK_FALSE(*same);

    // A narrower query that selects the original Claim matches again.
    ContextQuery narrow = query();
    narrow.only = {ClaimId{1}};
    auto again = h.context.verify(held(kSpace, Rights::Read), record, narrow);
    REQUIRE(again.has_value());
    CHECK(*again);
}

TEST_CASE("verify refuses records that are not committed view records, and missing capabilities") {
    Harness h;
    h.remember(claim(1, "tea", 1));
    AuditLog log;
    h.context.record_to(log);
    REQUIRE(h.context.assemble(held(kSpace, Rights::Read), GoalId{7}, StepId{3}, query()).has_value());
    AuditRecord record = log.entries().back();

    AuditRecord other = record;
    other.contract = "memory.record";
    CHECK(h.context.verify(held(kSpace, Rights::Read), other, query()).error() == ContextError::NotAViewRecord);
    AuditRecord denied = record;
    denied.verdict = Verdict::Denied;
    CHECK(h.context.verify(held(kSpace, Rights::Read), denied, query()).error() == ContextError::NotAViewRecord);

    CHECK(h.context.verify(CapSet{}, record, query()).error() == ContextError::MissingCapability);
}

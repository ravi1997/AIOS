#include "aios/services/consolidation.hpp"

#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/context.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/memory.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kSpace{100};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

static_assert(Judge<ConsolidationJudge>);

Claim episode(std::uint64_t id, std::string drink, ObjectId subject = ObjectId{1}, Label label = kTrusted) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = subject;
    c.predicate = "ordered";
    c.object = std::move(drink);
    c.recorded_at = id;
    c.status = EpistemicStatus::UserAsserted;
    c.label = label;
    c.owner = kAlice;
    return c;
}

ConsolidationJudge judge() {
    return ConsolidationJudge{"ordered", "prefers", 3, ClaimId{50}, 100, JudgeId{4}};
}

}  // namespace

TEST_CASE("three matching episodes yield a cited, untrusted preference proposal") {
    const ContextView view(
        {episode(1, "tea"), episode(2, "coffee"), episode(3, "tea"), episode(4, "tea", ObjectId{1}, kUntrusted)},
        kPlenty);
    auto p = judge().judge(view, kPlenty);
    REQUIRE(p.has_value());
    CHECK(p->value.predicate == "prefers");
    CHECK(p->value.object == "tea");
    CHECK(p->value.status == EpistemicStatus::ModelInferred);
    CHECK(p->value.provenance.evidence_claims == std::vector<ClaimId>{ClaimId{1}, ClaimId{3}, ClaimId{4}});
    CHECK(p->justification == p->value.provenance.evidence_claims);
    CHECK(p->value.label.tainted());
    CHECK(p->label.tainted());
    REQUIRE(p->confidence.has_value());
    CHECK(*p->confidence == doctest::Approx(0.75));
}

TEST_CASE("too few episodes, or too little budget, yields no proposal") {
    const ContextView view({episode(1, "tea"), episode(2, "tea"), episode(3, "coffee", ObjectId{2})}, kPlenty);
    CHECK(judge().judge(view, kPlenty).error().code == JudgeErrorCode::NoAnswer);
    const ContextView enough({episode(1, "tea"), episode(2, "tea"), episode(3, "tea")}, kPlenty);
    CHECK(judge().judge(enough, Budget{}).error().code == JudgeErrorCode::OverBudget);
}

TEST_CASE("ties are broken deterministically by subject, then value") {
    const ContextView view(
        {episode(1, "tea", ObjectId{2}), episode(2, "tea", ObjectId{2}), episode(3, "tea", ObjectId{2}),
         episode(4, "milk", ObjectId{1}), episode(5, "milk", ObjectId{1}), episode(6, "milk", ObjectId{1})},
        kPlenty);
    auto p = judge().judge(view, kPlenty);
    REQUIRE(p.has_value());
    CHECK(p->value.subject == ObjectId{1});
    CHECK(p->value.object == "milk");
}

TEST_CASE("a consolidated preference enters Memory only through a Governor-checked memory.record") {
    ContractRegistry contracts = ContractRegistry::builtin();
    REQUIRE(MemoryService::register_contracts(contracts));
    REQUIRE(KnowledgeService::register_contracts(contracts));
    REQUIRE(ContextService::register_contracts(contracts));
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};
    MemoryService memory{audit, gov, table, aios::test::kMemorySecret};
    ContextService context{knowledge, memory};
    REQUIRE(memory.open_space(kSpace, kAlice));
    CapSet caps;
    caps.add(*table.mint_root(kAlice, kSpace, Rights::Read | Rights::Create));

    for (const Claim& c : {episode(1, "tea"), episode(2, "tea"), episode(3, "tea")}) {
        const StepSpec spec{StepId{c.id.v},
                            "record",
                            {Effect{Operation::Create, kSpace, ContentRef::of(MemoryService::payload_for(c.id)),
                                    Reversibility::Reversible, c.label, "memory.record"}},
                            Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, caps, kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "episode").has_value());
    }
    ContextQuery q;
    q.memory_spaces = {kSpace};
    q.budget = kPlenty;
    q.now = 10;
    auto view_id = context.assemble(caps, GoalId{1}, StepId{10}, q);
    REQUIRE(view_id.has_value());

    auto preference = judge().judge(*context.view(*view_id), kPlenty);
    REQUIRE(preference.has_value());
    const Proposal<StepSpec> step = propose_consolidation(*preference, kSpace, StepId{11});
    CHECK(step.value.effects.front().argument_label.tainted());

    auto auth = gov.authorize(step, caps, kPlenty);
    REQUIRE(auth.has_value());
    REQUIRE(memory.record(*auth, preference->value, "preference").has_value());
    auto stored = memory.read_own(caps, kSpace, ClaimId{50});
    REQUIRE(stored.has_value());
    CHECK(stored->predicate == "prefers");
    CHECK(stored->provenance.evidence_claims.size() == 3);
}

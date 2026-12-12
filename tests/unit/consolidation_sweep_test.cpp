#include "aios/sim/consolidation_sweep.hpp"

#include <string>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/sim/event_queue.hpp"

using namespace aios::core;
using namespace aios::services;
using aios::sim::ConsolidationSweep;
using aios::sim::EventQueue;

namespace {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kSpace{100};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

struct Harness {
    CapTable table;
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(MemoryService::register_contracts(r));
        REQUIRE(KnowledgeService::register_contracts(r));
        REQUIRE(ContextService::register_contracts(r));
        return r;
    }();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};
    MemoryService memory{audit, gov, table, aios::test::kMemorySecret};
    ContextService context{knowledge, memory};
    EventQueue queue;
    CapSet caps = [this] {
        CapSet s;
        s.add(*table.mint_root(kAlice, kSpace, Rights::Read | Rights::Create));
        return s;
    }();

    Harness() { REQUIRE(memory.open_space(kSpace, kAlice)); }

    void episode(std::uint64_t id, std::string drink) {
        Claim c{};
        c.id = ClaimId{id};
        c.subject = ObjectId{1};
        c.predicate = "ordered";
        c.object = std::move(drink);
        c.recorded_at = queue.now();
        c.valid_from = queue.now();
        c.status = EpistemicStatus::UserAsserted;
        const Effect e{Operation::Create,         kSpace,   MemoryService::payload_for(c.id),
                       Reversibility::Reversible, kTrusted, "memory.record"};
        auto auth = gov.authorize(
            Proposal<StepSpec>{
                StepSpec{StepId{100 + id}, "record", {e}, Budget{1, 0, 0}}, {}, {}, kTrusted, {}, JudgeId{1}},
            caps, kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "episode").has_value());
    }

    ConsolidationSweep::Config config() {
        return ConsolidationSweep::Config{kSpace, caps,
                                          ConsolidationJudge{"ordered", "prefers", 3, ClaimId{500}, 0, JudgeId{4}}, 10};
    }
};

}  // namespace

TEST_CASE("the sweep records a preference once enough episodes repeat, and only once") {
    Harness h;
    ConsolidationSweep sweep{h.queue, h.memory, h.context, h.gov, h.config()};
    sweep.arm();
    h.episode(1, "tea");
    h.episode(2, "tea");
    h.queue.run(10);
    CHECK(sweep.sweeps() == 1);
    CHECK(sweep.recorded() == 0);

    h.episode(3, "tea");
    h.queue.run(30);  // two more sweeps over the same evidence
    CHECK(sweep.sweeps() == 3);
    CHECK(sweep.recorded() == 1);
    auto pref = h.memory.read_own(h.caps, kSpace, ClaimId{500});
    REQUIRE(pref.has_value());
    CHECK(pref->predicate == "prefers");
    CHECK(pref->object == "tea");
    CHECK(pref->status == EpistemicStatus::ModelInferred);
    CHECK(pref->label.tainted());
    CHECK(pref->provenance.evidence_claims.size() == 3);

    // New evidence makes a new preference with a fresh id; the old one stays.
    h.episode(4, "tea");
    h.queue.run(40);
    CHECK(sweep.recorded() == 2);
    CHECK(h.memory.read_own(h.caps, kSpace, ClaimId{501})->provenance.evidence_claims.size() == 4);
}

TEST_CASE("the sweep acts only with the capabilities it was given") {
    Harness h;
    h.episode(1, "tea");
    h.episode(2, "tea");
    h.episode(3, "tea");
    ConsolidationSweep::Config cfg = h.config();
    cfg.caps = CapSet{};
    cfg.caps.add(*h.table.mint_root(kAlice, kSpace, Rights::Read));  // no Create
    ConsolidationSweep sweep{h.queue, h.memory, h.context, h.gov, cfg};
    sweep.arm();
    h.queue.run(30);
    CHECK(sweep.sweeps() == 3);
    CHECK(sweep.recorded() == 0);
    CHECK_FALSE(h.memory.read_own(h.caps, kSpace, ClaimId{500}).has_value());
}

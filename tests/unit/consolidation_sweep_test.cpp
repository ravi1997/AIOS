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
        const Effect e{Operation::Create,         kSpace,   ContentRef::of(MemoryService::payload_for(c.id)),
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

namespace {

constexpr PrincipalId kBob{2};
constexpr ObjectId kBobSpace{200};

void record_episode(Harness& h, ObjectId space, const CapSet& caps, std::uint64_t id, std::string drink) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{1};
    c.predicate = "ordered";
    c.object = std::move(drink);
    c.recorded_at = h.queue.now();
    c.valid_from = h.queue.now();
    c.status = EpistemicStatus::UserAsserted;
    const Effect e{Operation::Create,         space,    ContentRef::of(MemoryService::payload_for(c.id)),
                   Reversibility::Reversible, kTrusted, "memory.record"};
    auto auth = h.gov.authorize(
        Proposal<StepSpec>{
            StepSpec{StepId{100 + id}, "record", {e}, Budget{1, 0, 0}}, {}, {}, kTrusted, {}, JudgeId{1}},
        caps, kPlenty);
    REQUIRE(auth.has_value());
    REQUIRE(h.memory.record(*auth, c, "episode").has_value());
}

}  // namespace

TEST_CASE("the sweep consolidates every enrolled space with that space's own capabilities") {
    Harness h;
    REQUIRE(h.memory.open_space(kBobSpace, kBob));
    CapSet bob;
    bob.add(*h.table.mint_root(kBob, kBobSpace, Rights::Read | Rights::Create));
    for (std::uint64_t i = 1; i <= 3; ++i) {
        h.episode(i, "tea");
        record_episode(h, kBobSpace, bob, 10 + i, "coffee");
    }

    ConsolidationSweep sweep{h.queue, h.memory, h.context, h.gov, h.config()};
    CHECK(sweep.enroll(kBobSpace, bob));
    CHECK_FALSE(sweep.enroll(kBobSpace, bob));  // once
    CHECK_FALSE(sweep.enroll(kSpace, h.caps));  // the configured space is already enrolled
    CHECK(sweep.enrolled() == 2);
    sweep.arm();
    h.queue.run(20);  // two sweeps: each space's preference once

    CHECK(sweep.recorded() == 2);
    auto alices = h.memory.read_own(h.caps, kSpace, ClaimId{500});
    auto bobs = h.memory.read_own(bob, kBobSpace, ClaimId{501});
    REQUIRE(alices.has_value());
    REQUIRE(bobs.has_value());
    CHECK(alices->object == "tea");
    CHECK(bobs->object == "coffee");
    CHECK(h.memory.owner_of(ClaimId{501}) == kBob);
}

TEST_CASE("a space without the right capabilities, or withdrawn, does not stop the others") {
    Harness h;
    REQUIRE(h.memory.open_space(kBobSpace, kBob));
    CapSet bob;
    bob.add(*h.table.mint_root(kBob, kBobSpace, Rights::Read | Rights::Create));
    CapSet bob_read_only;
    bob_read_only.add(*h.table.mint_root(kBob, kBobSpace, Rights::Read));
    for (std::uint64_t i = 1; i <= 3; ++i) {
        record_episode(h, kBobSpace, bob, 10 + i, "coffee");
    }

    ConsolidationSweep sweep{h.queue, h.memory, h.context, h.gov, h.config()};
    REQUIRE(sweep.enroll(kBobSpace, bob_read_only));
    sweep.arm();
    h.episode(1, "tea");
    h.episode(2, "tea");
    h.episode(3, "tea");
    h.queue.run(10);
    CHECK(sweep.recorded() == 1);  // Alice's; Bob's sweep had no Create
    CHECK(h.memory.read_own(h.caps, kSpace, ClaimId{500})->object == "tea");

    CHECK(sweep.withdraw(kBobSpace));
    CHECK_FALSE(sweep.withdraw(kBobSpace));
    CHECK(sweep.enrolled() == 1);
    CHECK(sweep.enroll(kBobSpace, bob));
    CHECK(sweep.withdraw(kBobSpace));
    h.queue.run(30);
    CHECK(sweep.recorded() == 1);  // withdrawn before it could record
}

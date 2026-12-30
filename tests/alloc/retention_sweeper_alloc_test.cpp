// A sweep that throws part-way (allocation failure inside MemoryService::expire) must still count
// the grants it already dropped (review of #649): dropped_grants() never falls behind
// expired_grants().

#include <cstddef>
#include <cstdint>
#include <new>
#include <string>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"
#include "aios/sim/retention_sweeper.hpp"
#include "alloc_counter.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kSpace{100};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

struct Harness {
    CapTable table;
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(MemoryService::register_contracts(r));
        return r;
    }();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    MemoryService memory{audit, gov, table, aios::test::kMemorySecret};

    Harness() { REQUIRE(memory.open_space(kSpace, kAlice)); }

    void record(std::uint64_t id) {
        Claim c{};
        c.id = ClaimId{id};
        c.subject = ObjectId{1};
        c.predicate = "said";
        c.object = "x";
        c.status = EpistemicStatus::UserAsserted;
        StepSpec spec{StepId{1}, "memory.record", {}, Budget{1, 0, 0}};
        spec.effects.push_back(Effect{Operation::Create, kSpace, ContentRef::of(MemoryService::payload_for(c.id)),
                                      Reversibility::Reversible, kTrusted, "memory.record"});
        CapSet held;
        held.add(*table.mint_root(kAlice, kSpace, Rights::Create));
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "note").has_value());
    }

    void share(std::uint64_t id, PrincipalId with, Instant until) {
        StepSpec spec{StepId{2}, "memory.share", {}, Budget{1, 0, 0}};
        spec.effects.push_back(Effect{Operation::Write, kSpace,
                                      ContentRef::of(MemoryService::share_payload(ClaimId{id}, with, until)),
                                      Reversibility::Reversible, kTrusted, "memory.share"});
        CapSet sharer;
        sharer.add(*table.mint_root(kAlice, kSpace, Rights::Write | Rights::Delegate));
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, sharer, kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(memory.share(*auth, ClaimId{id}, with, until).has_value());
    }
};

}  // namespace

TEST_CASE("a sweep that throws still counts the grants it dropped (review of #649)") {
    bool threw_after_a_drop = false;
    for (std::size_t n = 0;; ++n) {
        Harness h;
        h.memory.set_retention("note", 40);  // the records are due when their grants end
        h.record(1);
        h.record(2);
        h.share(1, PrincipalId{2}, 40);
        h.share(2, PrincipalId{3}, 40);
        aios::sim::EventQueue queue;
        aios::sim::RetentionSweeper sweeper{queue, h.memory};
        sweeper.arm();
        bool threw = false;
        {
            const FailAllocation fail{n};
            try {
                queue.run(40);
            } catch (const std::bad_alloc&) {
                threw = true;
            }
        }
        CHECK(sweeper.dropped_grants() == h.memory.expired_grants());
        threw_after_a_drop = threw_after_a_drop || (threw && h.memory.expired_grants() > 0);
        if (!threw) {
            CHECK(sweeper.dropped_grants() == 2);
            break;
        }
    }
    CHECK(threw_after_a_drop);  // the loop reached a failure between two drops
}

// A RetentionReview restore that fails to allocate leaves the suggestions and the cascades shown
// with them as they were (review of #678).

#include <cstdint>
#include <new>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"
#include "aios/sim/retention_review.hpp"
#include "alloc_counter.hpp"

using namespace aios::core;
using namespace aios::services;
using aios::sim::EventQueue;
using aios::sim::RetentionReview;

namespace retention_alloc_test {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kSpace{100};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

struct Host {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(MemoryService::register_contracts(r));
        return r;
    }();
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    MemoryService memory{audit, gov, table, aios::test::kMemorySecret};

    Host() { REQUIRE(memory.open_space(kSpace, kAlice)); }

    CapSet caps(Rights r) {
        CapSet s;
        s.add(*table.mint_root(kAlice, kSpace, r));
        return s;
    }

    void record(std::uint64_t id, std::vector<ClaimId> cites = {}) {
        Claim c{};
        c.id = ClaimId{id};
        c.subject = ObjectId{1};
        c.predicate = "said";
        c.object = "tea";
        c.status = cites.empty() ? EpistemicStatus::UserAsserted : EpistemicStatus::ModelInferred;
        c.provenance.evidence_claims = std::move(cites);
        StepSpec spec{StepId{1}, StepName{"memory.record"}, {}, Budget{1, 0, 0}};
        spec.effects.push_back(Effect{Operation::Create, kSpace, ContentRef::of(MemoryService::payload_for(c.id)),
                                      Reversibility::Reversible, kTrusted, "memory.record"});
        auto auth =
            gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, caps(Rights::Create), kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "episode").has_value());
    }
};

}  // namespace retention_alloc_test

TEST_CASE("a failed RetentionReview restore keeps its suggestions and their cascades (review of #678)") {
    retention_alloc_test::Host h;
    h.record(1);
    h.record(2, {ClaimId{1}});  // forgetting 1 forgets 2
    h.record(3);
    EventQueue queue;
    RetentionReview review{queue, h.memory, h.caps(Rights::Read), 100, 50};
    review.sweep(200);
    REQUIRE(review.pending().size() == 3);
    REQUIRE(review.takes(ClaimId{1}) == std::vector{ClaimId{2}});

    // A saved state where 3 was snoozed.
    RetentionReview other{queue, h.memory, h.caps(Rights::Read), 100, 50};
    other.sweep(200);
    REQUIRE(other.snooze_pending(RetentionReview::Idle{retention_alloc_test::kSpace, ClaimId{3}, 0}, 400,
                                 [&] { return other.dismiss(ClaimId{3}); }));
    const auto saved = other.state();

    const auto before = review.state();
    bool restored = false;
    for (std::size_t n = 0; n < 256 && !restored; ++n) {
        try {
            const FailAllocation fail{n};
            review.restore(saved, 210);
            restored = true;
        } catch (const std::bad_alloc&) {
            CHECK(review.state() == before);
            CHECK(review.takes(ClaimId{1}) == std::vector{ClaimId{2}});
        }
    }
    REQUIRE(restored);
    CHECK(review.state() == saved);
    CHECK(review.takes(ClaimId{1}) == std::vector{ClaimId{2}});
}

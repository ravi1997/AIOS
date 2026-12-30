// A restore whose checking sweep throws part-way (allocation failure) leaves the review as it was
// (review of #664): no unchecked saved entry reaches pending(), dismissed() or state().

#include <algorithm>
#include <cstddef>
#include <functional>
#include <new>
#include <string>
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

namespace {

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

    void record(std::uint64_t id, Instant at, std::vector<ClaimId> cites = {}) {
        Claim c{};
        if (!cites.empty()) {
            c.provenance.evidence_claims = std::move(cites);
        }
        c.id = ClaimId{id};
        c.subject = ObjectId{1};
        c.predicate = "said";
        c.object = "tea";
        c.valid_from = at;
        c.recorded_at = at;
        c.status =
            c.provenance.evidence_claims.empty() ? EpistemicStatus::UserAsserted : EpistemicStatus::ModelInferred;
        StepSpec spec{StepId{1}, StepName{"memory.record"}, {}, Budget{1, 0, 0}};
        spec.effects.push_back(Effect{Operation::Create, kSpace, ContentRef::of(MemoryService::payload_for(c.id)),
                                      Reversibility::Reversible, kTrusted, "memory.record"});
        auto auth =
            gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, caps(Rights::Create), kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "episode").has_value());
    }

    void recall(std::uint64_t id, Instant now) {
        const std::vector<ClaimId> only{ClaimId{id}};
        REQUIRE(memory.recall(caps(Rights::Read), kSpace, {}, now, only).has_value());
    }
};

}  // namespace

TEST_CASE("RetentionReview::restore keeps the old lists when its checking sweep throws (review of #664)") {
    Host h;
    EventQueue queue;
    h.record(1, 0);
    h.record(2, 0);
    RetentionReview review{queue, h.memory, h.caps(Rights::Read), 100, 50};
    review.sweep(150);
    REQUIRE(review.dismiss(ClaimId{1}));
    const auto before = review.state();
    REQUIRE(before.pending.size() == 1);
    REQUIRE(before.dismissed.size() == 1);
    // A forged entry the checking sweep would drop: record 9 does not exist.
    const RetentionReview::State saved{{RetentionReview::Idle{kSpace, ClaimId{9}, 0}}, {}};
    bool threw_once = false;
    for (std::size_t n = 0; n < 1000; ++n) {
        bool threw = false;
        try {
            const FailAllocation fail{n};
            review.restore(saved, 200);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        if (!threw) {
            break;
        }
        threw_once = true;
        CHECK(review.state() == before);
    }
    CHECK(threw_once);
    CHECK_FALSE(std::ranges::contains(review.pending(), ClaimId{9}, &RetentionReview::Idle::record));  // checked away
}

TEST_CASE("RetentionReview::restore keeps the old takes() when its checking sweep throws (review of #672)") {
    Host h;
    EventQueue queue;
    h.record(1, 0);
    h.record(2, 0, {ClaimId{1}});  // inferred from 1
    h.record(3, 0, {ClaimId{2}});  // inferred from 2
    RetentionReview review{queue, h.memory, h.caps(Rights::Read), 100, 50};
    review.sweep(200);
    const auto before = review.state();
    REQUIRE(before.pending.size() == 3);
    REQUIRE(review.takes(ClaimId{1}) == std::vector{ClaimId{2}, ClaimId{3}});
    bool threw_once = false;
    for (std::size_t n = 0; n < 1000; ++n) {
        bool threw = false;
        try {
            const FailAllocation fail{n};
            review.restore(before, 300);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        if (!threw) {
            break;
        }
        threw_once = true;
        CHECK(review.state() == before);
        CHECK(review.takes(ClaimId{1}) == std::vector{ClaimId{2}, ClaimId{3}});
        CHECK(review.takes(ClaimId{2}) == std::vector{ClaimId{3}});
    }
    CHECK(threw_once);
    CHECK(review.takes(ClaimId{1}) == std::vector{ClaimId{2}, ClaimId{3}});
}

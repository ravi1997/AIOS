#include "aios/sim/retention_review.hpp"

#include <functional>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"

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
            c.status = EpistemicStatus::ModelInferred;
            c.provenance.evidence_claims = std::move(cites);
        }
        c.id = ClaimId{id};
        c.subject = ObjectId{1};
        c.predicate = "said";
        c.object = "tea";
        c.valid_from = at;
        c.recorded_at = at;
        if (c.provenance.evidence_claims.empty()) {
            c.status = EpistemicStatus::UserAsserted;
        }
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

TEST_CASE("RetentionReview suggests records their owner has not recalled for the idle time (M2.92)") {
    Host h;
    EventQueue queue;
    h.record(1, 0);
    h.record(2, 0);
    h.record(3, 160);
    h.recall(2, 60);
    RetentionReview review{queue, h.memory, h.caps(Rights::Read), 100, 50};
    review.start();

    queue.run(110);  // sweep at 100: record 1 unused since 0; record 3 is not recorded yet then
    REQUIRE(review.pending().size() == 1);
    CHECK(review.pending()[0] == RetentionReview::Idle{kSpace, ClaimId{1}, 0});
    queue.run(210);  // sweep at 200: record 2 unused since its recall at 60
    REQUIRE(review.pending().size() == 2);
    CHECK(review.pending()[1] == RetentionReview::Idle{kSpace, ClaimId{2}, 60});

    // Dismissing keeps the record until the owner recalls it again.
    CHECK(review.dismiss(ClaimId{1}));
    CHECK_FALSE(review.dismiss(ClaimId{1}));
    CHECK(review.dismissed() == std::vector<RetentionReview::Idle>{{kSpace, ClaimId{1}, 0}});
    queue.run(260);
    CHECK(review.pending().size() == 1);
    h.recall(1, 270);
    queue.run(310);  // sweep at 300: the dismissal lapses; record 3 unused since 160
    CHECK(review.dismissed().empty());
    REQUIRE(review.pending().size() == 2);
    CHECK(review.pending()[1] == RetentionReview::Idle{kSpace, ClaimId{3}, 160});
    // A suggested record the owner recalls again is dropped.
    h.recall(2, 310);
    queue.run(360);
    REQUIRE(review.pending().size() == 1);
    CHECK(review.pending()[0].record == ClaimId{3});

    // Reconsidering takes a dismissal back.
    CHECK(review.dismiss(ClaimId{3}));
    CHECK(review.reconsider(ClaimId{3}));
    CHECK_FALSE(review.reconsider(ClaimId{3}));
    queue.run(410);  // sweep at 400: record 3 again (since 160) and record 1 (since 270), oldest first
    REQUIRE(review.pending().size() == 2);
    CHECK(review.pending()[0] == RetentionReview::Idle{kSpace, ClaimId{3}, 160});
    CHECK(review.pending()[1] == RetentionReview::Idle{kSpace, ClaimId{1}, 270});

    review.stop();
    queue.run();
    CHECK(queue.empty());
}

TEST_CASE("RetentionReview state round-trips (M2.94)") {
    Host h;
    EventQueue queue;
    h.record(1, 0);
    RetentionReview review{queue, h.memory, h.caps(Rights::Read), 100, 50};
    review.sweep(100);
    REQUIRE(review.dismiss(ClaimId{1}));
    const RetentionReview::State saved = review.state();
    RetentionReview again{queue, h.memory, h.caps(Rights::Read), 100, 50};
    again.restore(saved, 150);
    CHECK(again.pending().empty());  // still dismissed
    CHECK(again.state() == saved);
}

TEST_CASE("RetentionReview does not suggest a record whose forgetting would take a used record with it (M2.97)") {
    Host h;
    EventQueue queue;
    h.record(1, 0);
    h.record(2, 0, {ClaimId{1}});  // inferred from 1
    h.record(3, 0, {ClaimId{2}});  // inferred from 2
    h.record(4, 0);
    const auto stats = h.memory.recall_stats(h.caps(Rights::Read), kSpace);
    REQUIRE(stats.has_value());
    CHECK((*stats)[0].cited_by == std::vector{ClaimId{2}});
    CHECK((*stats)[1].cited_by == std::vector{ClaimId{3}});
    CHECK((*stats)[2].cited_by.empty());

    h.recall(3, 60);
    RetentionReview review{queue, h.memory, h.caps(Rights::Read), 100, 50};
    review.sweep(100);
    // Forgetting 1 or 2 would cascade into 3, which is still in use; 4 stands alone.
    REQUIRE(review.pending().size() == 1);
    CHECK(review.pending()[0].record == ClaimId{4});
    review.sweep(200);                      // 3 has gone unused too: the whole chain may be suggested
    REQUIRE(review.pending().size() == 4);  // oldest first, then by record id
    CHECK(review.pending()[0] == RetentionReview::Idle{kSpace, ClaimId{1}, 0});
    CHECK(review.pending()[1] == RetentionReview::Idle{kSpace, ClaimId{2}, 0});
    CHECK(review.pending()[2] == RetentionReview::Idle{kSpace, ClaimId{4}, 0});
    CHECK(review.pending()[3] == RetentionReview::Idle{kSpace, ClaimId{3}, 60});
    // Each suggestion shows what its forgetting takes along (M2.102).
    CHECK(review.takes(ClaimId{1}) == std::vector{ClaimId{2}, ClaimId{3}});
    CHECK(review.takes(ClaimId{2}) == std::vector{ClaimId{3}});
    CHECK(review.takes(ClaimId{3}).empty());
    CHECK(review.takes(ClaimId{4}).empty());
    // A dismissed record is no longer pending, so it takes nothing, before any further sweep.
    REQUIRE(review.dismiss(ClaimId{2}));
    CHECK(review.takes(ClaimId{2}).empty());
    // Nor is 1 suggested any more: forgetting it would take the kept 2 along (review of #673).
    CHECK_FALSE(std::ranges::contains(review.pending(), ClaimId{1}, &RetentionReview::Idle::record));
    CHECK(review.takes(ClaimId{1}).empty());
    REQUIRE(review.reconsider(ClaimId{2}));
    // Using a dependent again withdraws what would cascade into it.
    h.recall(2, 210);
    review.sweep(250);
    REQUIRE(review.pending().size() == 2);
    CHECK(review.pending()[0].record == ClaimId{4});
    CHECK(review.pending()[1].record == ClaimId{3});
    CHECK(review.takes(ClaimId{1}).empty());  // no longer pending
}

TEST_CASE("a RetentionReview destroyed while a sweep is queued is not touched by it (review of #662)") {
    Host h;
    EventQueue queue;
    h.record(1, 0);
    {
        RetentionReview stopped{queue, h.memory, h.caps(Rights::Read), 100, 50};
        stopped.start();
        stopped.stop();
        RetentionReview running{queue, h.memory, h.caps(Rights::Read), 100, 50};
        running.start();
    }  // both gone with their ticks still queued
    queue.run();  // ASan reports any use of the destroyed reviews
    CHECK(queue.empty());

    // Stopping and starting again still sweeps.
    RetentionReview review{queue, h.memory, h.caps(Rights::Read), 10, 50};
    review.start();
    review.stop();
    review.start();
    queue.run(queue.now() + 60);
    CHECK(review.pending().size() == 1);
    review.stop();
    queue.run();
    CHECK(queue.empty());
}

TEST_CASE("RetentionReview lists suggestions and dismissals oldest first, not by record id (review of #661)") {
    Host h;
    EventQueue queue;
    h.record(1, 0);
    h.record(2, 0);
    h.recall(1, 20);  // the lower id was used more recently
    RetentionReview review{queue, h.memory, h.caps(Rights::Read), 100, 50};
    review.sweep(150);
    REQUIRE(review.pending().size() == 2);
    CHECK(review.pending()[0].record == ClaimId{2});
    CHECK(review.pending()[1].record == ClaimId{1});
    REQUIRE(review.dismiss(ClaimId{1}));  // dismissed newest first
    REQUIRE(review.dismiss(ClaimId{2}));
    REQUIRE(review.dismissed().size() == 2);
    CHECK(review.dismissed()[0].record == ClaimId{2});
    CHECK(review.dismissed()[1].record == ClaimId{1});
}

TEST_CASE("RetentionReview does not suggest a cascade into a record the user chose to keep (review of #667)") {
    Host h;
    EventQueue queue;
    h.record(1, 0);
    h.record(2, 0, {ClaimId{1}});  // inferred from 1
    RetentionReview review{queue, h.memory, h.caps(Rights::Read), 100, 50};
    review.sweep(100);
    REQUIRE(review.pending().size() == 2);
    // Keeping 2 also keeps 1: forgetting 1 would forget 2 with it.
    REQUIRE(review.dismiss(ClaimId{2}));
    review.sweep(150);
    CHECK(review.pending().empty());
    // Taking the dismissal back lets the chain be suggested again.
    REQUIRE(review.reconsider(ClaimId{2}));
    review.sweep(200);
    CHECK(review.pending().size() == 2);
}

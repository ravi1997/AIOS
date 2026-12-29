#include "aios/sim/share_review.hpp"

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/memory.hpp"

using namespace aios::core;
using namespace aios::services;
using aios::sim::EventQueue;
using aios::sim::ShareReview;
using aios::sim::ShareReviewSweep;

namespace {

constexpr PrincipalId kAlice{1};
constexpr PrincipalId kBob{2};
constexpr PrincipalId kCarol{3};
constexpr ObjectId kSpace{100};
constexpr ObjectId kBobSpace{200};
constexpr ObjectId kCarolSpace{300};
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

    Instant now = 0;  ///< The audit clock: when each grant is made.

    Host() {
        audit.set_clock([this] { return now; });
        REQUIRE(memory.open_space(kSpace, kAlice));
        REQUIRE(memory.open_space(kBobSpace, kBob));
        REQUIRE(memory.open_space(kCarolSpace, kCarol));
    }

    CapSet caps(ObjectId space, PrincipalId who, Rights r) {
        CapSet s;
        s.add(*table.mint_root(who, space, r));
        return s;
    }

    void apply(const char* contract, Operation op, std::string payload, Rights rights,
               const std::function<void(const Authorized<StepSpec>&)>& run) {
        StepSpec spec{StepId{1}, StepName{contract}, {}, Budget{1, 0, 0}};
        spec.effects.push_back(
            Effect{op, kSpace, ContentRef::of(std::move(payload)), Reversibility::Reversible, kTrusted, contract});
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}},
                                  caps(kSpace, kAlice, rights), kPlenty);
        REQUIRE(auth.has_value());
        run(*auth);
    }

    void record(std::uint64_t id) {
        Claim c{};
        c.id = ClaimId{id};
        c.subject = ObjectId{1};
        c.predicate = "said";
        c.object = "tea";
        c.valid_from = 0;
        c.recorded_at = 0;
        c.status = EpistemicStatus::UserAsserted;
        apply("memory.record", Operation::Create, MemoryService::payload_for(c.id), Rights::Create,
              [&](const Authorized<StepSpec>& a) { REQUIRE(memory.record(a, c, "episode").has_value()); });
    }

    /// The grant decisions behind what kSpace shares with `with` now (Exposure::grants, M2.88a).
    std::vector<AuditId> grants(PrincipalId with) {
        const auto exposed = memory.exposure(caps(kSpace, kAlice, Rights::Read), kSpace, now);
        REQUIRE(exposed.has_value());
        for (const Exposure& e : *exposed) {
            if (e.with == with) {
                return e.grants;
            }
        }
        return {};
    }
    void share(std::uint64_t id, PrincipalId with) {
        apply("memory.share", Operation::Write, MemoryService::share_payload(ClaimId{id}, with),
              Rights::Write | Rights::Delegate,
              [&](const Authorized<StepSpec>& a) { REQUIRE(memory.share(a, ClaimId{id}, with).has_value()); });
    }
};

}  // namespace

TEST_CASE("ShareReview names the grantees who have not recalled anything shared with them for the idle time") {
    Host h;
    h.record(1);
    h.record(2);
    h.now = 10;
    h.share(1, kBob);
    h.share(2, kCarol);
    ShareReview review{h.memory, h.caps(kSpace, kAlice, Rights::Read), 100};

    // Granted at 10: nobody has been idle for 100 yet.
    auto idle = review.review(kSpace, 100);
    REQUIRE(idle.has_value());
    CHECK(idle->empty());

    // Carol recalls at 60; Bob never does. The first review comes late, and still counts from
    // the grant (M2.87), not from when it first looked.
    REQUIRE(h.memory.recall(h.caps(kCarolSpace, kCarol, Rights::Read), kCarolSpace, {}, 60).has_value());
    ShareReview late{h.memory, h.caps(kSpace, kAlice, Rights::Read), 100};
    idle = late.review(kSpace, 110);
    REQUIRE(idle.has_value());
    CHECK(*idle == std::vector{kBob});
    idle = review.review(kSpace, 160);
    REQUIRE(idle.has_value());
    CHECK(*idle == std::vector{kBob, kCarol});  // by principal

    // The grant to Bob ends and comes back at 180: the review counts from the new grant.
    h.apply("memory.unshare", Operation::Write, MemoryService::share_payload(ClaimId{1}, kBob),
            Rights::Write | Rights::Delegate,
            [&](const Authorized<StepSpec>& a) { REQUIRE(h.memory.unshare(a, ClaimId{1}, kBob).has_value()); });
    idle = review.review(kSpace, 170);
    REQUIRE(idle.has_value());
    CHECK(*idle == std::vector{kCarol});
    h.now = 180;
    h.share(1, kBob);
    idle = review.review(kSpace, 270);
    REQUIRE(idle.has_value());
    CHECK(*idle == std::vector{kCarol});
    idle = review.review(kSpace, 280);
    REQUIRE(idle.has_value());
    CHECK(*idle == std::vector{kBob, kCarol});

    CHECK(review.review(kBobSpace, 300).error().code == MemoryError::Code::MissingCapability);
}

TEST_CASE("MemoryService::open_spaces lists the open spaces the caller can read (M2.88)") {
    Host h;
    CHECK(h.memory.open_spaces(h.caps(kSpace, kAlice, Rights::Read)) == std::vector{kSpace});
    CapSet both = h.caps(kSpace, kAlice, Rights::Read);
    both.add(*h.table.mint_root(kBob, kBobSpace, Rights::Read));
    CHECK(h.memory.open_spaces(both) == std::vector{kSpace, kBobSpace});
    CHECK(h.memory.open_spaces(h.caps(kSpace, kAlice, Rights::Write)).empty());  // Read is needed
}

TEST_CASE("ShareReviewSweep suggests idle grants periodically and the user can dismiss them (M2.88)") {
    Host h;
    EventQueue queue;
    h.audit.set_clock([&queue] { return queue.now(); });
    h.record(1);
    h.record(2);
    h.share(1, kBob);
    h.share(2, kCarol);
    CapSet read = h.caps(kSpace, kAlice, Rights::Read);
    read.add(*h.table.mint_root(kBob, kBobSpace, Rights::Read));
    ShareReviewSweep sweep{queue, h.memory, read, 100, 50};
    sweep.start();

    queue.run(60);
    CHECK(sweep.pending().empty());
    REQUIRE(h.memory.recall(h.caps(kCarolSpace, kCarol, Rights::Read), kCarolSpace, {}, 70).has_value());
    queue.run(110);  // sweep at 100: Bob idle since 0
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].space == kSpace);
    CHECK(sweep.pending()[0].with == kBob);
    CHECK(sweep.pending()[0].since == 0);
    queue.run(210);  // sweep at 200: Carol idle since 70; Bob is not listed twice
    REQUIRE(sweep.pending().size() == 2);
    CHECK(sweep.pending()[1].with == kCarol);
    CHECK(sweep.pending()[1].since == 70);

    // Dismissing keeps the grant: the sweep does not suggest it again while it stays idle...
    CHECK(sweep.dismiss(kSpace, kBob));
    CHECK_FALSE(sweep.dismiss(kSpace, kBob));  // no longer pending
    CHECK(sweep.dismissed() == std::vector<ShareReviewSweep::Idle>{{kSpace, kBob, 0, h.grants(kBob)}});
    queue.run(310);
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].with == kCarol);
    // ...but once Bob uses it and goes idle again, that is a new suggestion.
    REQUIRE(h.memory.recall(h.caps(kBobSpace, kBob, Rights::Read), kBobSpace, {}, 320).has_value());
    queue.run(410);
    CHECK(sweep.pending().size() == 1);
    queue.run(460);  // sweep at 450: idle since 320
    REQUIRE(sweep.pending().size() == 2);
    CHECK(sweep.pending()[1].with == kBob);
    CHECK(sweep.pending()[1].since == 320);
    CHECK(sweep.dismissed().empty());  // the old dismissal no longer applies

    // A suggestion whose grant has gone, or that the grantee used again, is dropped.
    REQUIRE(h.memory.recall(h.caps(kCarolSpace, kCarol, Rights::Read), kCarolSpace, {}, 470).has_value());
    queue.run(510);
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].with == kBob);

    // Reconsidering a dismissal lets the next sweep suggest it again.
    CHECK(sweep.dismiss(kSpace, kBob));
    CHECK(sweep.reconsider(kSpace, kBob));
    CHECK_FALSE(sweep.reconsider(kSpace, kBob));
    queue.run(560);
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].with == kBob);

    sweep.stop();
    queue.run();
    CHECK(queue.empty());
}

TEST_CASE("ShareReviewSweep keeps the user's dismissals across a restart (M2.94)") {
    Host h;
    EventQueue queue;
    h.audit.set_clock([&queue] { return queue.now(); });
    h.record(1);
    h.record(2);
    h.share(1, kBob);
    h.share(2, kCarol);
    const CapSet read = h.caps(kSpace, kAlice, Rights::Read);
    ShareReviewSweep::State saved;
    {
        ShareReviewSweep sweep{queue, h.memory, read, 100, 50};
        sweep.sweep(100);
        REQUIRE(sweep.pending().size() == 2);
        REQUIRE(sweep.dismiss(kSpace, kBob));
        saved = sweep.state();
    }
    CHECK(saved.pending == std::vector<ShareReviewSweep::Idle>{{kSpace, kCarol, 0, h.grants(kCarol)}});
    CHECK(saved.dismissed == std::vector<ShareReviewSweep::Idle>{{kSpace, kBob, 0, h.grants(kBob)}});

    // A fresh sweep with the saved state does not suggest Bob again.
    ShareReviewSweep again{queue, h.memory, read, 100, 50};
    again.restore(saved, 150);
    CHECK(again.state() == saved);
    // A restored entry that no longer holds is dropped by the next sweep.
    REQUIRE(h.memory.recall(h.caps(kCarolSpace, kCarol, Rights::Read), kCarolSpace, {}, 160).has_value());
    again.sweep(170);
    CHECK(again.pending().empty());
    CHECK(again.dismissed().size() == 1);
}

TEST_CASE("a ShareReviewSweep destroyed while a sweep is queued is not touched by it (review of #658)") {
    Host h;
    EventQueue queue;
    h.record(1);
    h.share(1, kBob);
    const CapSet read = h.caps(kSpace, kAlice, Rights::Read);
    {
        ShareReviewSweep stopped{queue, h.memory, read, 100, 50};
        stopped.start();
        stopped.stop();
        ShareReviewSweep running{queue, h.memory, read, 100, 50};
        running.start();
    }  // both gone with their ticks still queued
    queue.run();  // ASan reports any use of the destroyed sweeps
    CHECK(queue.empty());

    // Stopping and starting again still sweeps, once per period.
    ShareReviewSweep sweep{queue, h.memory, read, 10, 50};
    sweep.start();
    sweep.stop();
    sweep.start();
    queue.run(queue.now() + 60);
    CHECK(sweep.pending().size() == 1);
    sweep.stop();
    queue.run();
    CHECK(queue.empty());
}

TEST_CASE("a ShareReviewSweep restarted after a stop sweeps a full period after the restart (review of #658)") {
    Host h;
    EventQueue queue;
    h.record(1);
    h.share(1, kBob);  // granted at 0, idle from 10 on
    ShareReviewSweep sweep{queue, h.memory, h.caps(kSpace, kAlice, Rights::Read), 10, 50};
    sweep.start();  // would sweep at 50
    sweep.stop();
    queue.schedule_after(40, [] {});
    queue.run(40);
    REQUIRE(queue.now() == 40);
    sweep.start();  // every 50 from 40: the first sweep is at 90, not at the stopped tick's 50
    queue.run(60);
    CHECK(sweep.pending().empty());
    queue.run(95);
    CHECK(sweep.pending().size() == 1);
    sweep.stop();
    queue.run();
}

TEST_CASE("restored review state is checked before it shows (review of #664)") {
    Host h;
    EventQueue queue;
    h.audit.set_clock([&queue] { return queue.now(); });
    h.record(1);
    h.record(2);
    h.share(1, kBob);    // granted at 0
    h.share(2, kCarol);  // granted at 0
    const CapSet read = h.caps(kSpace, kAlice, Rights::Read);
    REQUIRE(h.memory.recall(h.caps(kCarolSpace, kCarol, Rights::Read), kCarolSpace, {}, 90).has_value());
    using Idle = ShareReviewSweep::Idle;

    // Forged or stale: Carol has been idle only since 90, so at 100 she is not idle for 100 yet,
    // even though the saved entry names her real `since`. Repeats and a suggestion that is also
    // dismissed are folded.
    ShareReviewSweep::State forged;
    forged.pending = {Idle{kSpace, kCarol, 90, h.grants(kCarol)}, Idle{kSpace, kBob, 0, h.grants(kBob)},
                      Idle{kSpace, kBob, 0, h.grants(kBob)}};
    forged.dismissed = {Idle{kSpace, kBob, 0, h.grants(kBob)}, Idle{kSpace, kBob, 0, h.grants(kBob)}};
    ShareReviewSweep sweep{queue, h.memory, read, 100, 50};
    sweep.restore(forged, 100);
    CHECK(sweep.pending().empty());
    CHECK(sweep.dismissed() == std::vector<Idle>{{kSpace, kBob, 0, h.grants(kBob)}});

    // A different idle time also applies to what was saved under the old one.
    ShareReviewSweep longer{queue, h.memory, read, 500, 50};
    longer.restore(ShareReviewSweep::State{{Idle{kSpace, kBob, 0, h.grants(kBob)}}, {}}, 200);
    CHECK(longer.pending().empty());
}

TEST_CASE("ShareReviewSweep lists suggestions and dismissals oldest first, also when restored (review of #664)") {
    Host h;
    EventQueue queue;
    h.audit.set_clock([&queue] { return queue.now(); });
    h.record(1);
    h.record(2);
    h.share(1, kBob);    // granted at 0
    h.share(2, kCarol);  // granted at 0
    // Bob, the lower id, used his grant more recently than Carol.
    REQUIRE(h.memory.recall(h.caps(kBobSpace, kBob, Rights::Read), kBobSpace, {}, 70).has_value());
    const CapSet read = h.caps(kSpace, kAlice, Rights::Read);
    using Idle = ShareReviewSweep::Idle;

    ShareReviewSweep sweep{queue, h.memory, read, 100, 50};
    sweep.sweep(200);
    CHECK(sweep.pending() ==
          std::vector<Idle>{{kSpace, kCarol, 0, h.grants(kCarol)}, {kSpace, kBob, 70, h.grants(kBob)}});
    REQUIRE(sweep.dismiss(kSpace, kBob));  // dismissed newest first
    REQUIRE(sweep.dismiss(kSpace, kCarol));
    CHECK(sweep.dismissed() ==
          std::vector<Idle>{{kSpace, kCarol, 0, h.grants(kCarol)}, {kSpace, kBob, 70, h.grants(kBob)}});

    ShareReviewSweep restored{queue, h.memory, read, 100, 50};
    restored.restore(
        ShareReviewSweep::State{{},
                                {Idle{kSpace, kBob, 70, h.grants(kBob)}, Idle{kSpace, kCarol, 0, h.grants(kCarol)}}},
        200);
    CHECK(restored.dismissed() ==
          std::vector<Idle>{{kSpace, kCarol, 0, h.grants(kCarol)}, {kSpace, kBob, 70, h.grants(kBob)}});
    ShareReviewSweep again{queue, h.memory, read, 100, 50};
    again.restore(
        ShareReviewSweep::State{{Idle{kSpace, kBob, 70, h.grants(kBob)}, Idle{kSpace, kCarol, 0, h.grants(kCarol)}},
                                {}},
        200);
    CHECK(again.pending() ==
          std::vector<Idle>{{kSpace, kCarol, 0, h.grants(kCarol)}, {kSpace, kBob, 70, h.grants(kBob)}});
}

TEST_CASE("a dismissal lapses on a re-grant whose decision is no newer than the idleness (M2.88a)") {
    Host h;
    EventQueue queue;
    h.audit.set_clock([&queue] { return queue.now(); });
    h.record(1);
    h.record(2);
    h.share(1, kBob);
    // A share of record 2 with Bob, decided now (tick 0) but applied only after the dismissal.
    StepSpec spec{StepId{2}, StepName{"memory.share"}, {}, Budget{1, 0, 0}};
    spec.effects.push_back(Effect{Operation::Write, kSpace,
                                  ContentRef::of(MemoryService::share_payload(ClaimId{2}, kBob)),
                                  Reversibility::Reversible, kTrusted, "memory.share"});
    auto late = h.gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}},
                                h.caps(kSpace, kAlice, Rights::Write | Rights::Delegate), kPlenty);
    REQUIRE(late.has_value());

    ShareReviewSweep sweep{queue, h.memory, h.caps(kSpace, kAlice, Rights::Read), 100, 50};
    sweep.start();
    queue.run(110);  // sweep at 100: Bob idle since 0 under one grant decision
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].grants.size() == 1);
    REQUIRE(sweep.dismiss(kSpace, kBob));
    queue.run(160);
    CHECK(sweep.pending().empty());  // the dismissal holds while the grants stay the same

    REQUIRE(h.memory.share(*late, ClaimId{2}, kBob).has_value());
    const auto exposed = h.memory.exposure(h.caps(kSpace, kAlice, Rights::Read), kSpace, 170);
    REQUIRE(exposed.has_value());
    REQUIRE(exposed->size() == 1);
    CHECK((*exposed)[0].granted_at == std::optional<Instant>{0});  // the new decision is as old
    CHECK((*exposed)[0].grants.size() == 2);

    queue.run(210);  // sweep at 200: still idle since 0, but under a new grant: suggested again
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].with == kBob);
    CHECK(sweep.pending()[0].since == 0);
    CHECK(sweep.pending()[0].grants.size() == 2);
    CHECK(sweep.dismissed().empty());
    sweep.stop();
    queue.run();
}

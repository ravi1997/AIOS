#include "aios/sim/scope_review.hpp"

#include <vector>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/sim/event_queue.hpp"

using namespace aios::core;
using namespace aios::services;
using aios::sim::EventQueue;
using aios::sim::ScopeReview;

namespace {

constexpr ObjectId kParent{7};
constexpr ObjectId kA{70};
constexpr ObjectId kB{71};
constexpr ObjectId kEmpty{72};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

struct Host {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(KnowledgeService::register_contracts(r));
        return r;
    }();
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};
    CapSet roots;

    Authorized<StepSpec> authorize(const char* contract, Operation op, ObjectId target, std::string payload,
                                   const CapSet& held) {
        const Effect e{op, target, ContentRef::of(std::move(payload)), Reversibility::Reversible, kTrusted, contract};
        const StepSpec spec{StepId{1}, StepName{contract}, {e}, Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty);
        REQUIRE(auth.has_value());
        return *auth;
    }

    void create(ObjectId scope, ObjectId under = kParent) {
        CapSet parent = roots;
        parent.add(*table.mint_root(kUser, kParent, Rights::Create));
        auto root = knowledge.create_scope(authorize("knowledge.create_scope", Operation::Create, under,
                                                     KnowledgeService::scope_payload(scope), parent),
                                           table, scope);
        REQUIRE(root.has_value());
        roots.add(*root);
    }

    void know(std::uint64_t id, ObjectId scope, Instant at) {
        Claim c{};
        c.id = ClaimId{id};
        c.subject = ObjectId{100 + id};
        c.predicate = "works_at";
        c.object = "acme";
        c.recorded_at = at;
        c.status = EpistemicStatus::UserAsserted;
        REQUIRE(knowledge
                    .assert_claim(authorize("knowledge.assert", Operation::Create, scope,
                                            KnowledgeService::payload_for(c.id), roots),
                                  c)
                    .has_value());
    }

    void read(ObjectId scope) { REQUIRE(knowledge.query(roots, scope, Pattern{}, AsOf{1000, 1000}).has_value()); }
};

}  // namespace

TEST_CASE("ScopeReview suggests Knowledge scopes nobody wrote or read for the idle time (M2.91)") {
    Host h;
    EventQueue queue;
    Instant clock = 0;  // the read clock; the queue's clock only moves to its events
    h.knowledge.set_read_clock([&clock] { return clock; });
    h.create(kA);
    h.create(kB);
    h.create(kEmpty);
    h.know(1, kA, 10);
    h.know(2, kB, 10);
    ScopeReview review{queue, h.knowledge, h.roots, 100, 50};
    review.start();

    queue.run(60);
    clock = 60;
    h.read(kB);
    queue.run(110);
    CHECK(review.pending().empty());
    queue.run(160);  // sweep at 150: A unused since 10
    REQUIRE(review.pending().size() == 1);
    CHECK(review.pending()[0] == ScopeReview::Idle{kA, 10});
    queue.run(210);  // sweep at 200: B unused since its read at 60; the empty scope never
    REQUIRE(review.pending().size() == 2);
    CHECK(review.pending()[1] == ScopeReview::Idle{kB, 60});

    // Dismissing keeps the scope until it is used again.
    CHECK(review.dismiss(kA));
    CHECK_FALSE(review.dismiss(kA));
    CHECK(review.dismissed() == std::vector<ScopeReview::Idle>{{kA, 10}});
    queue.run(260);
    CHECK(review.pending().size() == 1);
    queue.run(265);
    h.know(3, kA, 270);  // a new assert: the dismissal lapses at the next sweep
    queue.run(310);
    CHECK(review.dismissed().empty());
    REQUIRE(review.pending().size() == 1);
    CHECK(review.pending()[0].scope == kB);
    // A suggested scope that is read again is dropped.
    clock = 310;
    h.read(kB);
    queue.run(360);
    CHECK(review.pending().empty());

    // Reconsidering takes a dismissal back.
    queue.run(410);  // sweep at 400: A unused since its assert at 270
    REQUIRE(review.pending().size() == 1);
    CHECK(review.pending()[0] == ScopeReview::Idle{kA, 270});
    CHECK(review.dismiss(kA));
    CHECK(review.reconsider(kA));
    CHECK_FALSE(review.reconsider(kA));
    queue.run(460);  // sweep at 450: A again, and B unused since 310
    REQUIRE(review.pending().size() == 2);
    CHECK(review.pending()[0] == ScopeReview::Idle{kA, 270});
    CHECK(review.pending()[1] == ScopeReview::Idle{kB, 310});

    review.stop();
    queue.run();
    CHECK(queue.empty());
}

TEST_CASE("ScopeReview and RetentionReview state round-trips (M2.94)") {
    Host h;
    EventQueue queue;
    h.create(kA);
    h.know(1, kA, 10);
    ScopeReview review{queue, h.knowledge, h.roots, 100, 50};
    review.sweep(200);
    REQUIRE(review.dismiss(kA));
    const ScopeReview::State saved = review.state();
    ScopeReview again{queue, h.knowledge, h.roots, 100, 50};
    again.restore(saved, 250);
    CHECK(again.pending().empty());  // still dismissed
    CHECK(again.state() == saved);
}

TEST_CASE("ScopeReview suggests a whole unused subtree once, by its root (M2.99)") {
    Host h;
    constexpr ObjectId kChild{73};
    Instant clock = 0;
    h.knowledge.set_read_clock([&clock] { return clock; });
    h.create(kA);
    h.create(kChild, kA);
    h.know(1, kA, 10);
    h.know(2, kChild, 20);
    EventQueue queue;
    ScopeReview review{queue, h.knowledge, h.roots, 100, 50};

    review.sweep(200);  // A's whole tree is unused since 20: A is suggested, not its child too
    CHECK(review.pending() == std::vector<ScopeReview::Idle>{{kA, 20}});
    clock = 210;
    h.read(kChild);
    review.sweep(250);  // reading the child is a use of A's tree
    CHECK(review.pending().empty());
    review.sweep(350);
    CHECK(review.pending() == std::vector<ScopeReview::Idle>{{kA, 210}});

    // When the parent is in use but the child is not, the child is suggested on its own.
    h.know(3, kA, 360);
    review.sweep(400);
    CHECK(review.pending() == std::vector<ScopeReview::Idle>{{kChild, 210}});
}

TEST_CASE("a ScopeReview destroyed while a sweep is queued is not touched by it (review of #661)") {
    Host h;
    EventQueue queue;
    h.create(kA);
    h.know(1, kA, 0);
    {
        ScopeReview stopped{queue, h.knowledge, h.roots, 100, 50};
        stopped.start();
        stopped.stop();
        ScopeReview running{queue, h.knowledge, h.roots, 100, 50};
        running.start();
    }  // both gone with their ticks still queued
    queue.run();  // ASan reports any use of the destroyed reviews
    CHECK(queue.empty());

    // Stopping and starting again still sweeps.
    ScopeReview review{queue, h.knowledge, h.roots, 10, 50};
    review.start();
    review.stop();
    review.start();
    queue.run(queue.now() + 60);
    CHECK(review.pending().size() == 1);
    review.stop();
    queue.run();
    CHECK(queue.empty());
}

TEST_CASE("ScopeReview lists suggestions and dismissals oldest first, not by scope id (review of #661)") {
    Host h;
    EventQueue queue;
    h.knowledge.set_read_clock([] { return Instant{0}; });
    h.create(kA);
    h.create(kB);
    h.know(2, kB, 10);
    h.know(1, kA, 20);  // the lower id was used more recently
    ScopeReview review{queue, h.knowledge, h.roots, 100, 50};
    review.sweep(150);
    REQUIRE(review.pending().size() == 2);
    CHECK(review.pending()[0] == ScopeReview::Idle{kB, 10});
    CHECK(review.pending()[1] == ScopeReview::Idle{kA, 20});
    REQUIRE(review.dismiss(kA));  // dismissed newest first
    REQUIRE(review.dismiss(kB));
    REQUIRE(review.dismissed().size() == 2);
    CHECK(review.dismissed()[0] == ScopeReview::Idle{kB, 10});
    CHECK(review.dismissed()[1] == ScopeReview::Idle{kA, 20});
}

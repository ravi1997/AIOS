#include "aios/sim/retention_sweeper.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/sim/event_queue.hpp"

using namespace aios::core;
using namespace aios::services;
using aios::sim::EventQueue;
using aios::sim::RetentionSweeper;

namespace {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kSpace{100};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

class SwitchableSink final : public AuditSink {
public:
    bool ok{true};
    [[nodiscard]] bool write(std::span<const AuditRecord> /*records*/) noexcept override { return ok; }
};

struct Harness {
    SwitchableSink sink;
    CapTable table;
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(MemoryService::register_contracts(r));
        return r;
    }();
    AuditLog audit{sink};
    Governor gov{Policy{}, contracts, table, audit};
    MemoryService memory{audit, gov, table, aios::test::kMemorySecret};
    CapSet held;

    Harness() {
        REQUIRE(memory.open_space(kSpace, kAlice));
        held.add(*table.mint_root(kAlice, kSpace, Rights::Create));
    }

    void record(std::uint64_t id, Instant at, std::string kind) {
        Claim c{};
        c.id = ClaimId{id};
        c.subject = ObjectId{1};
        c.predicate = "said";
        c.object = "x";
        c.valid_from = at;
        c.recorded_at = at;
        c.status = EpistemicStatus::UserAsserted;
        StepSpec spec{StepId{1}, "memory.record", {}, Budget{1, 0, 0}};
        spec.effects.push_back(Effect{Operation::Create, kSpace, ContentRef::of(MemoryService::payload_for(c.id)),
                                      Reversibility::Reversible, kTrusted, "memory.record"});
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, std::move(kind)).has_value());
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

TEST_CASE("next_expiry is the earliest retention deadline of a live record") {
    Harness h;
    CHECK(h.memory.next_expiry() == std::nullopt);
    h.record(1, 10, "conversation");
    CHECK(h.memory.next_expiry() == std::nullopt);  // no retention for the kind yet

    h.memory.set_retention("conversation", 100);
    h.memory.set_retention("scratch", 20);
    h.record(2, 50, "scratch");
    CHECK(h.memory.next_expiry() == Instant{70});
    CHECK(h.memory.expire(70) == 1);
    CHECK(h.memory.next_expiry() == Instant{110});
}

TEST_CASE("next_expiry saturates instead of wrapping") {
    Harness h;
    h.memory.set_retention("forever-ish", UINT64_MAX);
    h.record(1, 10, "forever-ish");
    CHECK(h.memory.next_expiry() == Instant{UINT64_MAX});
}

TEST_CASE("the sweeper erases each record on the virtual clock at its deadline") {
    Harness h;
    EventQueue queue;
    RetentionSweeper sweeper{queue, h.memory};
    h.memory.set_retention("conversation", 100);
    h.record(1, 0, "conversation");
    h.record(2, 30, "conversation");
    sweeper.arm();

    queue.run(99);
    CHECK(h.memory.size() == 2);
    queue.run(100);
    CHECK(h.memory.size() == 1);
    CHECK(h.memory.owner_of(ClaimId{2}) == kAlice);
    queue.run();
    CHECK(h.memory.size() == 0);
    CHECK(queue.now() == 130);
    CHECK(sweeper.erased() == 2);
    CHECK(queue.empty());  // nothing left to expire, so nothing stays scheduled
}

TEST_CASE("arming again for an earlier deadline sweeps at that deadline") {
    Harness h;
    EventQueue queue;
    RetentionSweeper sweeper{queue, h.memory};
    h.memory.set_retention("conversation", 100);
    h.memory.set_retention("scratch", 5);
    h.record(1, 0, "conversation");
    sweeper.arm();
    h.record(2, 0, "scratch");
    sweeper.arm();

    queue.run(5);
    CHECK(h.memory.size() == 1);
    CHECK(h.memory.owner_of(ClaimId{1}) == kAlice);
    queue.run();
    CHECK(h.memory.size() == 0);
    CHECK(sweeper.erased() == 2);
}

TEST_CASE("a sweep that cannot tombstone stops instead of spinning, keeping the record") {
    Harness h;
    EventQueue queue;
    RetentionSweeper sweeper{queue, h.memory};
    h.memory.set_retention("conversation", 10);
    h.record(1, 0, "conversation");
    sweeper.arm();
    h.sink.ok = false;

    CHECK(queue.run() == 1);
    CHECK(h.memory.size() == 1);
    CHECK(sweeper.stalled());
    CHECK(queue.empty());
}

TEST_CASE("the sweeper drops timed grants at their end time and counts them (M2.80)") {
    Harness h;
    EventQueue queue;
    RetentionSweeper sweeper{queue, h.memory};
    h.record(1, 0, "note");
    h.record(2, 0, "note");
    h.share(1, PrincipalId{2}, 40);
    h.share(2, PrincipalId{2}, 60);
    h.share(2, PrincipalId{3}, 60);
    sweeper.arm();

    queue.run(40);
    CHECK(sweeper.dropped_grants() == 1);
    CHECK(sweeper.erased() == 0);
    queue.run();
    CHECK(queue.now() == 60);
    CHECK(sweeper.dropped_grants() == 3);
    CHECK(h.memory.expired_grants() == 3);
    CHECK(h.memory.size() == 2);  // no record erased
    CapSet reader;
    reader.add(*h.table.mint_root(kAlice, kSpace, Rights::Read));
    const auto history = h.memory.share_history(reader, kSpace);
    REQUIRE(history.has_value());
    REQUIRE(history->size() == 6);
    CHECK(history->back().kind == ShareEvent::Kind::Expired);
    CHECK(history->back().at == Instant{60});
    CHECK(queue.empty());
}

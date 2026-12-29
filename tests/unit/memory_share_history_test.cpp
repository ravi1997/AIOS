#include <algorithm>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/memory.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr PrincipalId kAlice{1};
constexpr PrincipalId kBob{2};
constexpr ObjectId kAliceSpace{100};
constexpr ObjectId kBobSpace{200};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

CapTable& table() {
    static CapTable t;
    return t;
}

CapSet caps(ObjectId space, Rights r, PrincipalId by) {
    CapSet set;
    set.add(*table().mint_root(by, space, r));
    return set;
}

Claim episode(std::uint64_t id, std::string object, Instant at = 10) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{1};
    c.predicate = "said";
    c.object = std::move(object);
    c.valid_from = at;
    c.recorded_at = at;
    c.status = EpistemicStatus::UserAsserted;
    return c;
}

/// Keeps nothing it is given: enough for a windowed log whose old records leave memory.
struct DropSink final : AuditSink {
    bool write(std::span<const AuditRecord> /*records*/) noexcept override { return true; }
};

struct Harness {
    DropSink sink;
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(MemoryService::register_contracts(r));
        return r;
    }();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table(), audit};
    MemoryService memory{audit, gov, table(), aios::test::kMemorySecret};

    Harness() { open(); }
    /// A Harness whose log keeps only about `window` recent decisions in memory.
    explicit Harness(std::size_t window) : audit{sink, window} { open(); }

    void open() {
        REQUIRE(memory.open_space(kAliceSpace, kAlice));
        REQUIRE(memory.open_space(kBobSpace, kBob));
    }

    std::expected<Authorized<StepSpec>, Denial> authorize(const ContractId& contract, Operation op, ObjectId space,
                                                          std::string payload, const CapSet& held) {
        StepSpec spec{StepId{1}, StepName{contract.view()}, {}, Budget{1, 0, 0}};
        spec.effects.push_back(
            Effect{op, space, ContentRef::of(std::move(payload)), Reversibility::Reversible, kTrusted, contract});
        return gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty, std::nullopt);
    }

    void record(const Claim& c) {
        auto auth = authorize("memory.record", Operation::Create, kAliceSpace, MemoryService::payload_for(c.id),
                              caps(kAliceSpace, Rights::Create, kAlice));
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "episode").has_value());
    }

    std::expected<void, MemoryError> share(ClaimId id, std::optional<Instant> until, std::string payload) {
        auto auth = authorize("memory.share", Operation::Write, kAliceSpace, std::move(payload),
                              caps(kAliceSpace, Rights::Write | Rights::Delegate, kAlice));
        REQUIRE(auth.has_value());
        return memory.share(*auth, id, kBob, until);
    }

    std::expected<void, MemoryError> unshare(ClaimId id) {
        auto auth = authorize("memory.unshare", Operation::Write, kAliceSpace, MemoryService::share_payload(id, kBob),
                              caps(kAliceSpace, Rights::Write | Rights::Delegate, kAlice));
        REQUIRE(auth.has_value());
        return memory.unshare(*auth, id, kBob);
    }

    void forget(ClaimId id) {
        StepSpec spec{StepId{7}, StepName{"memory.forget"}, {}, Budget{1, 0, 0}};
        spec.effects.push_back(Effect{Operation::Delete, kAliceSpace, ContentRef::of(MemoryService::payload_for(id)),
                                      Reversibility::Irreversible, kTrusted, "memory.forget"});
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}},
                                  caps(kAliceSpace, Rights::Delete, kAlice), kPlenty, UserApproval{StepId{7}, kAlice});
        REQUIRE(auth.has_value());
        REQUIRE(memory.forget(*auth, id).has_value());
    }

    std::size_t bob_sees(Instant now) {
        auto r = memory.recall(caps(kBobSpace, Rights::Read, kBob), kBobSpace, {}, now);
        REQUIRE(r.has_value());
        return r->size();
    }
};

}  // namespace

TEST_CASE("share_history lists grants given and dropped, in the order they happened") {
    Harness h;
    h.record(episode(1, "tea"));
    h.record(episode(2, "coffee"));
    REQUIRE(h.share(ClaimId{1}, Instant{50}, MemoryService::share_payload(ClaimId{1}, kBob, Instant{50})));
    const AuditId shared_1 = AuditId{h.audit.count()};
    REQUIRE(h.share(ClaimId{2}, std::nullopt, MemoryService::share_payload(ClaimId{2}, kBob)));
    REQUIRE(h.unshare(ClaimId{2}));
    const AuditId unshared_2 = AuditId{h.audit.count()};
    REQUIRE(h.unshare(ClaimId{2}));  // nothing left to drop: not listed again
    CHECK(h.memory.expire(60) == 0);

    const auto history = h.memory.share_history(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace);
    REQUIRE(history.has_value());
    REQUIRE(history->size() == 4);
    const ShareEvent& granted = (*history)[0];
    CHECK(granted.kind == ShareEvent::Kind::Granted);
    CHECK(granted.record == ClaimId{1});
    CHECK(granted.with == kBob);
    CHECK(granted.until == Instant{50});
    CHECK(granted.audit == shared_1);  // the Governor's decision; its record says when
    CHECK((*history)[1].kind == ShareEvent::Kind::Granted);
    CHECK((*history)[1].until == std::nullopt);
    CHECK((*history)[2].kind == ShareEvent::Kind::Unshared);
    CHECK((*history)[2].record == ClaimId{2});
    CHECK((*history)[2].audit == unshared_2);
    const ShareEvent& expired = (*history)[3];
    CHECK(expired.kind == ShareEvent::Kind::Expired);
    CHECK(expired.record == ClaimId{1});
    CHECK(expired.at == Instant{50});  // when the grant really ended, not when expire ran
    CHECK_FALSE(expired.audit.has_value());
}

TEST_CASE("share_history needs Read on the space and a known space") {
    Harness h;
    h.record(episode(1, "tea"));
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));
    CHECK(h.memory.share_history(caps(kBobSpace, Rights::Read, kBob), kAliceSpace).error().code ==
          MemoryError::Code::MissingCapability);
    CHECK(h.memory.share_history(caps(ObjectId{999}, Rights::Read, kAlice), ObjectId{999}).error().code ==
          MemoryError::Code::UnknownSpace);
    // Bob's own space lists only grants Bob gave, not the one shared into it.
    const auto bobs = h.memory.share_history(caps(kBobSpace, Rights::Read, kBob), kBobSpace);
    REQUIRE(bobs.has_value());
    CHECK(bobs->empty());
}

TEST_CASE("sharing again records a new grant with its new end time") {
    Harness h;
    h.record(episode(1, "tea"));
    REQUIRE(h.share(ClaimId{1}, Instant{50}, MemoryService::share_payload(ClaimId{1}, kBob, Instant{50})));
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));
    CHECK(h.memory.expire(60) == 0);  // the grant no longer ends at 50: nothing expires
    const auto history = h.memory.share_history(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace);
    REQUIRE(history.has_value());
    REQUIRE(history->size() == 2);
    CHECK((*history)[1].kind == ShareEvent::Kind::Granted);
    CHECK((*history)[1].until == std::nullopt);
}

TEST_CASE("share_history lists the grants dropped when their record is erased, with the tombstone") {
    Harness h;
    h.record(episode(1, "tea"));
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));
    h.forget(ClaimId{1});
    const AuditId tombstone = AuditId{h.audit.count()};
    CHECK(h.audit.entries().back().contract.view() == "memory.forget");
    CHECK(h.audit.entries().back().verdict == Verdict::Committed);

    const auto history = h.memory.share_history(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace);
    REQUIRE(history.has_value());
    REQUIRE(history->size() == 2);
    const ShareEvent& erased = (*history)[1];
    CHECK(erased.kind == ShareEvent::Kind::Erased);
    CHECK(erased.record == ClaimId{1});
    CHECK(erased.with == kBob);
    CHECK(erased.audit == tombstone);
}

TEST_CASE("share_history keeps a bounded window per space, newest last") {
    Harness h;
    h.memory.keep_share_history(2);
    for (const std::uint64_t id : {1U, 2U, 3U}) {
        h.record(episode(id, "tea"));
        REQUIRE(h.share(ClaimId{id}, std::nullopt, MemoryService::share_payload(ClaimId{id}, kBob)));
    }
    const auto history = h.memory.share_history(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace);
    REQUIRE(history.has_value());
    REQUIRE(history->size() == 2);
    CHECK((*history)[0].record == ClaimId{2});
    CHECK((*history)[1].record == ClaimId{3});
    CHECK_THROWS_AS(h.memory.keep_share_history(0), std::invalid_argument);
}

TEST_CASE("share_history_page walks the history after a cursor that survives the window") {
    Harness h;
    h.memory.keep_share_history(3);
    for (const std::uint64_t id : {1U, 2U, 3U}) {
        h.record(episode(id, "tea"));
        REQUIRE(h.share(ClaimId{id}, std::nullopt, MemoryService::share_payload(ClaimId{id}, kBob)));
    }
    const CapSet read = caps(kAliceSpace, Rights::Read, kAlice);
    const auto first = h.memory.share_history_page(read, kAliceSpace, 2, std::nullopt);
    REQUIRE(first.has_value());
    REQUIRE(first->events.size() == 2);
    CHECK(first->events[0].record == ClaimId{1});
    CHECK(first->events[0].seq == 1);
    CHECK(first->events[1].seq == 2);
    REQUIRE(first->next.has_value());
    CHECK(*first->next == ShareCursor{2});

    // Two more events push the first two out of the window; the cursor still names a position.
    REQUIRE(h.unshare(ClaimId{3}));
    REQUIRE(h.unshare(ClaimId{2}));
    const auto second = h.memory.share_history_page(read, kAliceSpace, 2, first->next);
    REQUIRE(second.has_value());
    REQUIRE(second->events.size() == 2);
    CHECK(second->events[0].seq == 3);
    CHECK(second->events[1].kind == ShareEvent::Kind::Unshared);
    CHECK(second->events[1].record == ClaimId{3});
    const auto last = h.memory.share_history_page(read, kAliceSpace, 2, second->next);
    REQUIRE(last.has_value());
    REQUIRE(last->events.size() == 1);
    CHECK(last->events[0].seq == 5);
    CHECK_FALSE(last->next.has_value());
    CHECK(first->more);
    CHECK(second->more);
    CHECK_FALSE(last->more);

    // limit 0: no events, a cursor that does not move, and `more` says events remain (M2.101).
    const auto none = h.memory.share_history_page(read, kAliceSpace, 0, std::nullopt);
    REQUIRE(none.has_value());
    CHECK(none->events.empty());
    CHECK(none->next == ShareCursor{0});
    CHECK(none->more);
    const auto past = h.memory.share_history_page(read, kAliceSpace, 0, ShareCursor{5});
    REQUIRE(past.has_value());
    CHECK_FALSE(past->more);

    CHECK(h.memory.share_history_page(caps(kBobSpace, Rights::Read, kBob), kAliceSpace, 2, std::nullopt).error().code ==
          MemoryError::Code::MissingCapability);
}

TEST_CASE("shared_with lists the records of a space shared with one principal, as unshare_all_plan drops them") {
    Harness h;
    for (const std::uint64_t id : {1U, 2U, 3U}) {
        h.record(episode(id, "tea"));
    }
    REQUIRE(h.share(ClaimId{3}, Instant{50}, MemoryService::share_payload(ClaimId{3}, kBob, Instant{50})));
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));
    const CapSet read = caps(kAliceSpace, Rights::Read, kAlice);
    const auto grants = h.memory.shared_with(read, kAliceSpace, kBob);
    REQUIRE(grants.has_value());
    REQUIRE(grants->size() == 2);  // by record id
    CHECK((*grants)[0].record == ClaimId{1});
    CHECK((*grants)[0].until == std::nullopt);
    CHECK((*grants)[1].record == ClaimId{3});
    CHECK((*grants)[1].until == Instant{50});

    const auto plan = h.memory.unshare_all_plan(read, kAliceSpace, kBob, GoalId{1}, StepId{10});
    REQUIRE(plan.has_value());
    REQUIRE(plan->records.size() == 1);
    CHECK(plan->records[0] == std::vector{ClaimId{1}, ClaimId{3}});

    const auto nobody = h.memory.shared_with(read, kAliceSpace, PrincipalId{77});
    REQUIRE(nobody.has_value());
    CHECK(nobody->empty());
    CHECK(h.memory.shared_with(caps(kBobSpace, Rights::Read, kBob), kAliceSpace, kBob).error().code ==
          MemoryError::Code::MissingCapability);
    CHECK(h.memory.shared_with(read, ObjectId{999}, kBob).error().code == MemoryError::Code::UnknownSpace);
}

TEST_CASE("shared_into names the decision that made each record visible to the grantee") {
    Harness h;
    h.record(episode(1, "tea"));
    REQUIRE(h.share(ClaimId{1}, Instant{50}, MemoryService::share_payload(ClaimId{1}, kBob, Instant{50})));
    const AuditId first{h.audit.count()};
    const CapSet bob = caps(kBobSpace, Rights::Read, kBob);
    auto seen = h.memory.shared_into(bob, kBobSpace, 10);
    REQUIRE(seen.has_value());
    REQUIRE(seen->size() == 1);
    CHECK(seen->front().granted == first);

    // Sharing again replaces the grant, and so the decision it names.
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));
    const AuditId again{h.audit.count()};
    seen = h.memory.shared_into(bob, kBobSpace, 10);
    REQUIRE(seen.has_value());
    REQUIRE(seen->size() == 1);
    CHECK(seen->front().granted == again);
    CHECK(seen->front().until == std::nullopt);
}

TEST_CASE("exposure sums up who can see a space's records now, per grantee") {
    Harness h;
    constexpr PrincipalId kCarol{3};
    for (const std::uint64_t id : {1U, 2U, 3U}) {
        h.record(episode(id, "tea"));
    }
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));
    REQUIRE(h.share(ClaimId{2}, Instant{40}, MemoryService::share_payload(ClaimId{2}, kBob, Instant{40})));
    {
        auto auth = h.authorize("memory.share", Operation::Write, kAliceSpace,
                                MemoryService::share_payload(ClaimId{3}, kCarol, Instant{30}),
                                caps(kAliceSpace, Rights::Write | Rights::Delegate, kAlice));
        REQUIRE(auth.has_value());
        REQUIRE(h.memory.share(*auth, ClaimId{3}, kCarol, Instant{30}).has_value());
    }
    const CapSet read = caps(kAliceSpace, Rights::Read, kAlice);

    const auto now = h.memory.exposure(read, kAliceSpace, 10);
    REQUIRE(now.has_value());
    REQUIRE(now->size() == 2);  // by grantee
    CHECK((*now)[0].with == kBob);
    CHECK((*now)[0].records == 2);
    CHECK((*now)[0].until == std::nullopt);  // one grant never ends
    CHECK((*now)[1].with == kCarol);
    CHECK((*now)[1].records == 1);
    CHECK((*now)[1].until == Instant{30});  // the last of its grants ends then

    // Grants past their end count as gone even before expire drops them.
    const auto later = h.memory.exposure(read, kAliceSpace, 35);
    REQUIRE(later.has_value());
    REQUIRE(later->size() == 1);  // Carol's only grant ended at 30
    CHECK((*later)[0].with == kBob);
    CHECK((*later)[0].records == 2);

    CHECK(h.memory.exposure(caps(kBobSpace, Rights::Read, kBob), kAliceSpace, 10).error().code ==
          MemoryError::Code::MissingCapability);
}

TEST_CASE("Memory notes when a grantee last recalled each shared record (M2.84)") {
    Harness h;
    h.record(episode(1, "tea"));
    h.record(episode(2, "coffee"));
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));
    REQUIRE(h.share(ClaimId{2}, std::nullopt, MemoryService::share_payload(ClaimId{2}, kBob)));
    const CapSet alice = caps(kAliceSpace, Rights::Read, kAlice);
    const CapSet bob = caps(kBobSpace, Rights::Read, kBob);

    auto grants = h.memory.shared_with(alice, kAliceSpace, kBob);
    REQUIRE(grants.has_value());
    CHECK_FALSE((*grants)[0].last_recall.has_value());  // never recalled yet

    // The owner recalling their own records is not a use of the grant.
    REQUIRE(h.memory.recall(alice, kAliceSpace, {}, 12).has_value());
    REQUIRE(h.bob_sees(15) == 2);
    // A page notes only the records it returns.
    const auto page = h.memory.recall_page(bob, kBobSpace, {}, 20, 1, std::nullopt);
    REQUIRE(page.has_value());
    REQUIRE(page->claims.size() == 1);
    CHECK(page->claims[0].id == ClaimId{1});

    grants = h.memory.shared_with(alice, kAliceSpace, kBob);
    REQUIRE(grants.has_value());
    CHECK((*grants)[0].last_recall == Instant{20});
    CHECK((*grants)[1].last_recall == Instant{15});
    // An earlier recall never moves the time back.
    REQUIRE(h.bob_sees(11) == 2);
    const auto exposed = h.memory.exposure(alice, kAliceSpace, 30);
    REQUIRE(exposed.has_value());
    REQUIRE(exposed->size() == 1);
    CHECK((*exposed)[0].last_recall == Instant{20});

    // Dropping the grant forgets its use: a new grant starts unused.
    REQUIRE(h.unshare(ClaimId{1}));
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));
    grants = h.memory.shared_with(alice, kAliceSpace, kBob);
    REQUIRE(grants.has_value());
    CHECK_FALSE((*grants)[0].last_recall.has_value());
    CHECK((*grants)[1].last_recall == Instant{15});
}

TEST_CASE("Memory records when each grant was made, from the share's audit record (M2.87)") {
    Harness h;
    Instant t = 10;
    h.audit.set_clock([&t] { return t; });
    h.record(episode(1, "tea"));
    h.record(episode(2, "coffee"));
    t = 20;
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));
    t = 30;
    REQUIRE(h.share(ClaimId{2}, std::nullopt, MemoryService::share_payload(ClaimId{2}, kBob)));
    const CapSet alice = caps(kAliceSpace, Rights::Read, kAlice);

    auto grants = h.memory.shared_with(alice, kAliceSpace, kBob);
    REQUIRE(grants.has_value());
    REQUIRE(grants->size() == 2);
    CHECK((*grants)[0].granted_at == Instant{20});
    CHECK((*grants)[1].granted_at == Instant{30});
    auto exposed = h.memory.exposure(alice, kAliceSpace, 40);
    REQUIRE(exposed.has_value());
    REQUIRE(exposed->size() == 1);
    CHECK((*exposed)[0].granted_at == Instant{30});  // the newest grant they hold

    // Sharing again is a new grant: its time replaces the old one.
    t = 50;
    REQUIRE(h.share(ClaimId{1}, Instant{90}, MemoryService::share_payload(ClaimId{1}, kBob, Instant{90})));
    grants = h.memory.shared_with(alice, kAliceSpace, kBob);
    REQUIRE(grants.has_value());
    CHECK((*grants)[0].granted_at == Instant{50});
    exposed = h.memory.exposure(alice, kAliceSpace, 60);
    REQUIRE(exposed.has_value());
    CHECK((*exposed)[0].granted_at == Instant{50});
    // A grant that has ended no longer counts.
    exposed = h.memory.exposure(alice, kAliceSpace, 95);
    REQUIRE(exposed.has_value());
    REQUIRE(exposed->size() == 1);
    CHECK((*exposed)[0].granted_at == Instant{30});
}

TEST_CASE("recall_stats says when the owner last recalled each of their records (M2.89)") {
    Harness h;
    h.record(episode(1, "tea"));
    h.record(episode(2, "coffee"));
    h.record(episode(3, "water"));
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));
    const CapSet alice = caps(kAliceSpace, Rights::Read, kAlice);

    auto stats = h.memory.recall_stats(alice, kAliceSpace);
    REQUIRE(stats.has_value());
    REQUIRE(stats->size() == 3);  // every record, by id, recalled or not
    CHECK((*stats)[0].record == ClaimId{1});
    CHECK_FALSE((*stats)[0].last_recall.has_value());

    // A grantee's recall is not the owner's use (that is GrantEntry::last_recall).
    REQUIRE(h.bob_sees(15) == 1);
    REQUIRE(h.memory.recall(alice, kAliceSpace, {}, 20).has_value());
    const std::vector<ClaimId> only{ClaimId{3}};
    REQUIRE(h.memory.recall(alice, kAliceSpace, {}, 30, only).has_value());
    // A page notes only the records it returns; an earlier recall never moves the time back.
    const auto page = h.memory.recall_page(alice, kAliceSpace, {}, 40, 1, std::nullopt);
    REQUIRE(page.has_value());
    REQUIRE(page->claims.size() == 1);
    const ClaimId paged = page->claims[0].id;
    REQUIRE(h.memory.recall(alice, kAliceSpace, {}, 12).has_value());

    stats = h.memory.recall_stats(alice, kAliceSpace);
    REQUIRE(stats.has_value());
    REQUIRE(stats->size() == 3);
    for (const RecallStat& s : *stats) {
        const Instant want = s.record == paged ? 40 : s.record == ClaimId{3} ? 30 : 20;
        CHECK(s.last_recall == want);
    }

    // Forgetting a record drops it.
    h.forget(ClaimId{2});
    stats = h.memory.recall_stats(alice, kAliceSpace);
    REQUIRE(stats.has_value());
    REQUIRE(stats->size() == 2);
    CHECK((*stats)[1].record == ClaimId{3});

    CHECK(h.memory.recall_stats(caps(kBobSpace, Rights::Read, kBob), kAliceSpace).error().code ==
          MemoryError::Code::MissingCapability);
    CHECK(h.memory.recall_stats(alice, ObjectId{999}).error().code == MemoryError::Code::UnknownSpace);
}

TEST_CASE("recall_stats_page walks recall_stats in pages by record id (M2.93)") {
    Harness h;
    for (const std::uint64_t id : {1U, 2U, 3U, 4U, 5U}) {
        h.record(episode(id, "tea"));
    }
    const CapSet alice = caps(kAliceSpace, Rights::Read, kAlice);
    REQUIRE(h.memory.recall(alice, kAliceSpace, {}, 20).has_value());

    const auto first = h.memory.recall_stats_page(alice, kAliceSpace, 2, std::nullopt);
    REQUIRE(first.has_value());
    REQUIRE(first->stats.size() == 2);
    CHECK(first->stats[0].record == ClaimId{1});
    CHECK(first->stats[1].last_recall == Instant{20});
    CHECK(first->next == ClaimId{2});

    // The cursor is a position: a record forgotten before it does not shift the next page.
    h.forget(ClaimId{3});
    const auto second = h.memory.recall_stats_page(alice, kAliceSpace, 2, first->next);
    REQUIRE(second.has_value());
    REQUIRE(second->stats.size() == 2);
    CHECK(second->stats[0].record == ClaimId{4});
    CHECK(second->stats[1].record == ClaimId{5});
    CHECK_FALSE(second->next.has_value());  // the last page
    CHECK(first->more);
    CHECK_FALSE(second->more);

    const auto empty = h.memory.recall_stats_page(alice, kAliceSpace, 2, ClaimId{5});
    REQUIRE(empty.has_value());
    CHECK(empty->stats.empty());
    CHECK_FALSE(empty->next.has_value());
    CHECK_FALSE(empty->more);

    // Limit 0 reads nothing: `more` tells a first page from the last (review of #663).
    const auto none = h.memory.recall_stats_page(alice, kAliceSpace, 0, std::nullopt);
    REQUIRE(none.has_value());
    CHECK(none->stats.empty());
    CHECK(none->more);
    CHECK_FALSE(none->next.has_value());  // still "from the start"
    const auto later = h.memory.recall_stats_page(alice, kAliceSpace, 0, ClaimId{2});
    REQUIRE(later.has_value());
    CHECK(later->more);
    CHECK(later->next == ClaimId{2});
    CHECK(h.memory.recall_stats_page(caps(kBobSpace, Rights::Read, kBob), kAliceSpace, 2, std::nullopt).error().code ==
          MemoryError::Code::MissingCapability);
}

TEST_CASE("one grant of unknown time makes the exposure's grant time unknown (review of #657)") {
    Harness h{2};
    Instant t = 10;
    h.audit.set_clock([&t] { return t; });
    h.record(episode(1, "tea"));
    h.record(episode(2, "coffee"));
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));
    // Grant 2 is decided now but applied only after its decision has left the log's window.
    t = 100;
    auto late =
        h.authorize("memory.share", Operation::Write, kAliceSpace, MemoryService::share_payload(ClaimId{2}, kBob),
                    caps(kAliceSpace, Rights::Write | Rights::Delegate, kAlice));
    REQUIRE(late.has_value());
    for (std::uint64_t id = 3; id < 9; ++id) {
        h.record(episode(id, "filler", 100));
    }
    REQUIRE(h.memory.share(*late, ClaimId{2}, kBob, std::nullopt));

    const CapSet alice = caps(kAliceSpace, Rights::Read, kAlice);
    auto grants = h.memory.shared_with(alice, kAliceSpace, kBob);
    REQUIRE(grants.has_value());
    REQUIRE(grants->size() == 2);
    CHECK((*grants)[0].granted_at == Instant{10});
    CHECK_FALSE((*grants)[1].granted_at.has_value());
    auto exposed = h.memory.exposure(alice, kAliceSpace, 110);
    REQUIRE(exposed.has_value());
    REQUIRE(exposed->size() == 1);
    // Not 10: Bob may have been granted record 2 just now, so his grants' age is unknown.
    CHECK_FALSE((*exposed)[0].granted_at.has_value());
}

TEST_CASE("one Step sharing with two principals names each grant's own audit record (review of #653)") {
    Harness h;
    constexpr PrincipalId kCarol{3};
    constexpr ObjectId kCarolSpace{300};
    REQUIRE(h.memory.open_space(kCarolSpace, kCarol));
    h.record(episode(1, "tea"));
    StepSpec spec{StepId{1}, StepName{"memory.share"}, {}, Budget{1, 0, 0}};
    for (const PrincipalId with : {kBob, kCarol}) {
        spec.effects.push_back(Effect{Operation::Write, kAliceSpace,
                                      ContentRef::of(MemoryService::share_payload(ClaimId{1}, with)),
                                      Reversibility::Reversible, kTrusted, "memory.share"});
    }
    auto auth = h.gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}},
                                caps(kAliceSpace, Rights::Write | Rights::Delegate, kAlice), kPlenty, std::nullopt);
    REQUIRE(auth.has_value());
    const AuditId carols = auth->audit();  // the Step's last effect
    const AuditId bobs{carols.v - 1};      // one record per effect, in order, in one batch
    REQUIRE(h.memory.share(*auth, ClaimId{1}, kBob, std::nullopt));
    REQUIRE(h.memory.share(*auth, ClaimId{1}, kCarol, std::nullopt));

    const auto bob = h.memory.shared_into(caps(kBobSpace, Rights::Read, kBob), kBobSpace, 10);
    REQUIRE(bob.has_value());
    REQUIRE(bob->size() == 1);
    CHECK(bob->front().granted == bobs);
    const auto carol = h.memory.shared_into(caps(kCarolSpace, Rights::Read, kCarol), kCarolSpace, 10);
    REQUIRE(carol.has_value());
    REQUIRE(carol->size() == 1);
    CHECK(carol->front().granted == carols);
    // Each named record is the decision for that very effect.
    const auto args_of = [&](AuditId id) {
        const auto& entries = h.audit.entries();
        const auto it = std::ranges::find(entries, id.v, &AuditRecord::seq);
        REQUIRE(it != entries.end());
        return it->args;
    };
    CHECK(args_of(bobs) == ContentRef::of(MemoryService::share_payload(ClaimId{1}, kBob)).digest);
    CHECK(args_of(carols) == ContentRef::of(MemoryService::share_payload(ClaimId{1}, kCarol)).digest);
    const auto history = h.memory.share_history(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace);
    REQUIRE(history.has_value());
    REQUIRE(history->size() == 2);
    CHECK((*history)[0].audit == bobs);
    CHECK((*history)[1].audit == carols);
}

TEST_CASE(
    "sharing again after a grant lapsed starts a fresh recall history; a live renewal keeps it (review of #655)") {
    Harness h;
    Instant clock = 0;
    h.audit.set_clock([&clock] { return clock; });
    h.record(episode(1, "tea"));
    h.record(episode(2, "coffee"));
    REQUIRE(h.share(ClaimId{1}, Instant{20}, MemoryService::share_payload(ClaimId{1}, kBob, Instant{20})));
    REQUIRE(h.share(ClaimId{2}, Instant{20}, MemoryService::share_payload(ClaimId{2}, kBob, Instant{20})));
    REQUIRE(h.bob_sees(15) == 2);

    clock = 18;  // claim#2's grant is still live: renewing it keeps Bob's last recall
    REQUIRE(h.share(ClaimId{2}, Instant{40}, MemoryService::share_payload(ClaimId{2}, kBob, Instant{40})));
    clock = 30;  // claim#1's grant ended at 20, and no expiry sweep ran since
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));

    const auto grants = h.memory.shared_with(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace, kBob);
    REQUIRE(grants.has_value());
    REQUIRE(grants->size() == 2);
    CHECK((*grants)[0].record == ClaimId{1});
    CHECK_FALSE((*grants)[0].last_recall.has_value());  // the new grant was never used
    CHECK((*grants)[1].record == ClaimId{2});
    CHECK((*grants)[1].last_recall == Instant{15});
}

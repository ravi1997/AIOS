#include <optional>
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

struct Harness {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(MemoryService::register_contracts(r));
        return r;
    }();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table(), audit};
    MemoryService memory{audit, gov, table(), aios::test::kMemorySecret};

    Harness() {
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

    void record(const Claim& c, ObjectId space = kAliceSpace, PrincipalId owner = kAlice,
                const std::string& kind = "episode") {
        auto auth = authorize("memory.record", Operation::Create, space, MemoryService::payload_for(c.id),
                              caps(space, Rights::Create, owner));
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, kind).has_value());
    }

    /// Alice shares her record `id` with Bob, until `until` if given.
    void share_with_bob(std::uint64_t id, std::optional<Instant> until = std::nullopt) {
        auto auth = authorize("memory.share", Operation::Write, kAliceSpace,
                              MemoryService::share_payload(ClaimId{id}, kBob, until),
                              caps(kAliceSpace, Rights::Write | Rights::Delegate, kAlice));
        REQUIRE(auth.has_value());
        REQUIRE(memory.share(*auth, ClaimId{id}, kBob, until).has_value());
    }
};

std::vector<std::uint64_t> ids(const std::vector<Claim>& claims) {
    std::vector<std::uint64_t> out;
    for (const Claim& c : claims) {
        out.push_back(c.id.v);
    }
    return out;
}

}  // namespace

TEST_CASE("recall pages walk the space in record order, then id, with no gaps or repeats") {
    Harness h;
    h.record(episode(3, "c", 2));
    h.record(episode(1, "a", 1));
    h.record(episode(2, "b", 2));
    h.record(episode(4, "d", 5));
    h.record(episode(5, "e", 5));
    const CapSet alice = caps(kAliceSpace, Rights::Read, kAlice);

    auto first = h.memory.recall_page(alice, kAliceSpace, {}, 10, 2, std::nullopt);
    REQUIRE(first.has_value());
    CHECK(ids(first->claims) == std::vector<std::uint64_t>{1, 2});
    REQUIRE(first->next.has_value());
    auto second = h.memory.recall_page(alice, kAliceSpace, {}, 10, 2, first->next);
    REQUIRE(second.has_value());
    CHECK(ids(second->claims) == std::vector<std::uint64_t>{3, 4});
    auto last = h.memory.recall_page(alice, kAliceSpace, {}, 10, 2, second->next);
    REQUIRE(last.has_value());
    CHECK(ids(last->claims) == std::vector<std::uint64_t>{5});
    CHECK_FALSE(last->next.has_value());
}

TEST_CASE("a cursor stays valid when records before it are forgotten or new ones arrive") {
    Harness h;
    h.record(episode(1, "a", 1));
    h.record(episode(2, "b", 2));
    h.record(episode(3, "c", 3));
    const CapSet alice = caps(kAliceSpace, Rights::Read, kAlice);
    auto first = h.memory.recall_page(alice, kAliceSpace, {}, 10, 1, std::nullopt);
    REQUIRE(first.has_value());
    REQUIRE(first->next.has_value());
    h.record(episode(9, "late", 8));
    auto rest = h.memory.recall_page(alice, kAliceSpace, {}, 10, 10, first->next);
    REQUIRE(rest.has_value());
    CHECK(ids(rest->claims) == std::vector<std::uint64_t>{2, 3, 9});
    CHECK_FALSE(rest->next.has_value());
}

TEST_CASE("paged recall needs Read like recall, and a zero limit returns an empty page") {
    Harness h;
    h.record(episode(1, "a", 1));
    auto denied = h.memory.recall_page(caps(kBobSpace, Rights::Read, kBob), kAliceSpace, {}, 10, 5, std::nullopt);
    REQUIRE_FALSE(denied.has_value());
    CHECK(denied.error().code == MemoryError::Code::MissingCapability);
    auto empty = h.memory.recall_page(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace, {}, 10, 0, std::nullopt);
    REQUIRE(empty.has_value());
    CHECK(empty->claims.empty());
    CHECK(empty->next.has_value());  // more remain
}

TEST_CASE("a grantee pages through their own records and the ones shared with them, in one order") {
    Harness h;
    h.record(episode(1, "alice a", 1));
    h.record(episode(2, "alice b", 3));
    h.record(episode(3, "alice private", 4));
    h.record(episode(11, "bob a", 2), kBobSpace, kBob);
    h.record(episode(12, "bob b", 5), kBobSpace, kBob);
    h.share_with_bob(1);
    h.share_with_bob(2, Instant{50});
    const CapSet bob = caps(kBobSpace, Rights::Read, kBob);

    auto first = h.memory.recall_page(bob, kBobSpace, {}, 10, 2, std::nullopt);
    REQUIRE(first.has_value());
    CHECK(ids(first->claims) == std::vector<std::uint64_t>{1, 11});
    auto rest = h.memory.recall_page(bob, kBobSpace, {}, 10, 10, first->next);
    REQUIRE(rest.has_value());
    CHECK(ids(rest->claims) == std::vector<std::uint64_t>{2, 12});  // never Alice's unshared record
    CHECK_FALSE(rest->next.has_value());

    // The timed share ends between pages: the cursor still holds, the record just drops out.
    auto later = h.memory.recall_page(bob, kBobSpace, {}, 60, 10, first->next);
    REQUIRE(later.has_value());
    CHECK(ids(later->claims) == std::vector<std::uint64_t>{12});

    // Alice's own pages never show Bob's records.
    auto alice = h.memory.recall_page(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace, {}, 10, 10, std::nullopt);
    REQUIRE(alice.has_value());
    CHECK(ids(alice->claims) == std::vector<std::uint64_t>{1, 2, 3});
}

TEST_CASE("paged recall filters by kind before paging, like recall") {
    Harness h;
    h.record(episode(1, "a", 1));
    h.record(episode(2, "b", 2), kAliceSpace, kAlice, "preference");
    h.record(episode(3, "c", 3));
    h.record(episode(4, "d", 4), kAliceSpace, kAlice, "preference");
    const CapSet alice = caps(kAliceSpace, Rights::Read, kAlice);
    const std::vector<std::string> prefs{"preference"};

    auto first = h.memory.recall_page(alice, kAliceSpace, {}, 10, 1, std::nullopt, prefs);
    REQUIRE(first.has_value());
    CHECK(ids(first->claims) == std::vector<std::uint64_t>{2});
    auto rest = h.memory.recall_page(alice, kAliceSpace, {}, 10, 5, first->next, prefs);
    REQUIRE(rest.has_value());
    CHECK(ids(rest->claims) == std::vector<std::uint64_t>{4});
    CHECK_FALSE(rest->next.has_value());
}

TEST_CASE("shared_into lists what others share into a space, with owner and end, never content") {
    Harness h;
    h.record(episode(1, "alice a", 1));
    h.record(episode(2, "alice b", 3), kAliceSpace, kAlice, "preference");
    h.record(episode(3, "alice private", 4));
    h.record(episode(11, "bob a", 2), kBobSpace, kBob);
    h.share_with_bob(2, Instant{50});
    h.share_with_bob(1);
    const CapSet bob = caps(kBobSpace, Rights::Read, kBob);

    auto in = h.memory.shared_into(bob, kBobSpace, 10);
    REQUIRE(in.has_value());
    REQUIRE(in->size() == 2);  // by id; Bob's own record and Alice's unshared one are not listed
    CHECK((*in)[0].id == ClaimId{1});
    CHECK((*in)[0].owner == kAlice);
    CHECK((*in)[0].kind == "episode");
    CHECK((*in)[0].recorded_at == 1);
    CHECK_FALSE((*in)[0].until.has_value());
    CHECK((*in)[1].id == ClaimId{2});
    CHECK((*in)[1].kind == "preference");
    CHECK((*in)[1].until == std::optional<Instant>{50});

    // A share that has ended is no longer listed.
    auto later = h.memory.shared_into(bob, kBobSpace, 50);
    REQUIRE(later.has_value());
    REQUIRE(later->size() == 1);
    CHECK((*later)[0].id == ClaimId{1});

    // Alice's space has nothing shared into it; reading needs Read on the space.
    auto alice = h.memory.shared_into(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace, 10);
    REQUIRE(alice.has_value());
    CHECK(alice->empty());
    auto denied = h.memory.shared_into(caps(kAliceSpace, Rights::Read, kAlice), kBobSpace, 10);
    REQUIRE_FALSE(denied.has_value());
    CHECK(denied.error().code == MemoryError::Code::MissingCapability);
    auto unknown = h.memory.shared_into(bob, ObjectId{999}, 10);
    REQUIRE_FALSE(unknown.has_value());
    CHECK(unknown.error().code == MemoryError::Code::UnknownSpace);
}

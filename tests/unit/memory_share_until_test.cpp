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

    std::size_t bob_sees(Instant now) {
        auto r = memory.recall(caps(kBobSpace, Rights::Read, kBob), kBobSpace, {}, now);
        REQUIRE(r.has_value());
        return r->size();
    }
};

}  // namespace

TEST_CASE("a share with an end time is visible before it and not from it on") {
    Harness h;
    h.record(episode(1, "tea"));
    REQUIRE(h.share(ClaimId{1}, Instant{50}, MemoryService::share_payload(ClaimId{1}, kBob, Instant{50})));
    CHECK(h.bob_sees(49) == 1);
    CHECK(h.bob_sees(50) == 0);
    CHECK(h.bob_sees(500) == 0);
}

TEST_CASE("the end time is part of what was authorised") {
    Harness h;
    h.record(episode(1, "tea"));
    // Authorised for a share ending at 50: neither an open-ended nor a longer share passes.
    auto open = h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob, Instant{50}));
    REQUIRE_FALSE(open.has_value());
    CHECK(open.error().code == MemoryError::Code::NotAuthorized);
    auto longer = h.share(ClaimId{1}, Instant{90}, MemoryService::share_payload(ClaimId{1}, kBob, Instant{50}));
    REQUIRE_FALSE(longer.has_value());
    CHECK(h.bob_sees(20) == 0);
    // An open-ended authorisation does not stand for a timed one either.
    auto timed = h.share(ClaimId{1}, Instant{50}, MemoryService::share_payload(ClaimId{1}, kBob));
    REQUIRE_FALSE(timed.has_value());
}

TEST_CASE("next_expiry includes share end times and expire drops ended grants") {
    Harness h;
    h.record(episode(1, "tea"));
    h.record(episode(2, "coffee"));
    REQUIRE(h.share(ClaimId{1}, Instant{50}, MemoryService::share_payload(ClaimId{1}, kBob, Instant{50})));
    REQUIRE(h.share(ClaimId{2}, std::nullopt, MemoryService::share_payload(ClaimId{2}, kBob)));
    CHECK(h.memory.next_expiry() == Instant{50});

    auto before = h.memory.list(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace);
    REQUIRE(before.has_value());
    CHECK((*before)[0].shared_with == std::vector<PrincipalId>{kBob});
    CHECK((*before)[0].shared_until == std::vector<std::optional<Instant>>{Instant{50}});
    CHECK((*before)[1].shared_until == std::vector<std::optional<Instant>>{std::nullopt});

    CHECK(h.memory.expire(50) == 0);  // no record erased, one grant dropped
    CHECK(h.memory.next_expiry() == std::nullopt);
    auto after = h.memory.list(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace);
    REQUIRE(after.has_value());
    CHECK((*after)[0].shared_with.empty());
    CHECK((*after)[1].shared_with == std::vector<PrincipalId>{kBob});
    CHECK(h.bob_sees(20) == 1);  // the grant is gone, even for times before its end
}

TEST_CASE("sharing again replaces the end time") {
    Harness h;
    h.record(episode(1, "tea"));
    REQUIRE(h.share(ClaimId{1}, Instant{50}, MemoryService::share_payload(ClaimId{1}, kBob, Instant{50})));
    REQUIRE(h.share(ClaimId{1}, std::nullopt, MemoryService::share_payload(ClaimId{1}, kBob)));
    CHECK(h.bob_sees(500) == 1);
    CHECK(h.memory.next_expiry() == std::nullopt);
}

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

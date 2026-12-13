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
constexpr ObjectId kSpace{100};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

Claim episode(std::uint64_t id, std::string object, Instant at = 10) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{1};
    c.predicate = "ordered";
    c.object = std::move(object);
    c.valid_from = at;
    c.recorded_at = at;
    c.status = EpistemicStatus::UserAsserted;
    return c;
}

/// One host: its own capability table, Governor and Memory service, with Alice's space open.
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

    explicit Host(std::optional<std::uint64_t> quota = std::nullopt) {
        REQUIRE(memory.open_space(kSpace, kAlice, quota));
    }

    CapSet caps(Rights r) {
        CapSet s;
        s.add(*table.mint_root(kAlice, kSpace, r));
        return s;
    }

    Authorized<StepSpec> authorize(const char* contract, Operation op, const std::vector<std::string>& payloads,
                                   Rights rights) {
        StepSpec spec{StepId{1}, StepName{contract}, {}, Budget{1, 0, 0}};
        for (const auto& p : payloads) {
            spec.effects.push_back(
                Effect{op, kSpace, ContentRef::of(p), Reversibility::Reversible, kUntrusted, contract});
        }
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, caps(rights), kPlenty,
                                  UserApproval{StepId{1}, kAlice});
        REQUIRE(auth.has_value());
        return *auth;
    }

    Authorized<StepSpec> import_auth(const std::vector<ClaimId>& ids) {
        std::vector<std::string> payloads;
        for (const ClaimId id : ids) {
            payloads.push_back(MemoryService::payload_for(id));
        }
        return authorize("memory.record", Operation::Create, payloads, Rights::Create);
    }

    std::expected<void, MemoryError> try_record(const Claim& c, const char* kind) {
        return memory.record(import_auth({c.id}), c, kind);
    }
};

}  // namespace

TEST_CASE("with no kinds declared, any kind is recorded") {
    Host h;
    CHECK(h.try_record(episode(1, "tea"), "anything").has_value());
}

TEST_CASE("once a kind is declared, records of undeclared kinds are refused") {
    Host h;
    h.memory.declare_kind("episode", MemoryKind{});
    CHECK(h.try_record(episode(1, "tea"), "episode").has_value());
    CHECK(h.try_record(episode(2, "tea"), "gossip").error().code == MemoryError::Code::UndeclaredKind);
    CHECK_FALSE(h.memory.owner_of(ClaimId{2}).has_value());
}

TEST_CASE("a declared kind bounds each record's bytes and allows only its predicates") {
    Host h;
    const std::uint64_t small = MemoryService::record_bytes(episode(1, "tea"), "episode");
    h.memory.declare_kind("episode", MemoryKind{small, {"ordered", "visited"}});
    CHECK(h.try_record(episode(1, "tea"), "episode").has_value());
    CHECK(h.try_record(episode(2, "a much longer drink order"), "episode").error().code ==
          MemoryError::Code::KindViolation);
    Claim other = episode(3, "tea");
    other.predicate = "likes";
    CHECK(h.try_record(other, "episode").error().code == MemoryError::Code::KindViolation);
    other.predicate = "visited";
    other.object = "spa";
    CHECK(h.try_record(other, "episode").has_value());

    // Declaring again replaces the rules.
    h.memory.declare_kind("episode", MemoryKind{std::nullopt, {}});
    CHECK(h.try_record(episode(4, "a much longer drink order"), "episode").has_value());
    REQUIRE(h.memory.kind("episode").has_value());
    CHECK_FALSE(h.memory.kind("gossip").has_value());
}

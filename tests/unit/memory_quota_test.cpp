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

    void record(const Claim& c, const char* kind = "episode") {
        REQUIRE(memory.record(import_auth({c.id}), c, kind).has_value());
    }
};

}  // namespace

TEST_CASE("a space's quota bounds what it records, and forgetting frees room") {
    const std::uint64_t one = MemoryService::record_bytes(episode(1, "tea"), "episode");
    CHECK(one == 64 + std::string{"ordered"}.size() + 3 + std::string{"episode"}.size());
    Host h{2 * one};
    h.record(episode(1, "tea"));
    h.record(episode(2, "tea"));
    const Claim third = episode(3, "tea");
    CHECK(h.memory.record(h.import_auth({third.id}), third, "episode").error().code ==
          MemoryError::Code::QuotaExceeded);

    auto used = h.memory.usage(h.caps(Rights::Read), kSpace);
    REQUIRE(used.has_value());
    CHECK(used->bytes == 2 * one);
    CHECK(used->quota == 2 * one);
    CHECK(used->records == 2);
    CHECK(h.memory.list(h.caps(Rights::Read), kSpace)->front().bytes == one);

    const auto forget =
        h.authorize("memory.forget", Operation::Delete, {MemoryService::payload_for(ClaimId{1})}, Rights::Delete);
    REQUIRE(h.memory.forget(forget, ClaimId{1}).has_value());
    CHECK(h.memory.usage(h.caps(Rights::Read), kSpace)->bytes == one);
    REQUIRE(h.memory.record(h.import_auth({third.id}), third, "episode").has_value());
}

TEST_CASE("a space without a quota is unbounded, and usage needs Read") {
    Host h;
    h.record(episode(1, "tea"));
    CHECK_FALSE(h.memory.usage(h.caps(Rights::Read), kSpace)->quota.has_value());
    CHECK(h.memory.usage(h.caps(Rights::Create), kSpace).error().code == MemoryError::Code::MissingCapability);
    CHECK(h.memory.usage(h.caps(Rights::Read), ObjectId{999}).error().code == MemoryError::Code::UnknownSpace);
}

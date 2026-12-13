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
                                                          std::string payload, const CapSet& held,
                                                          Reversibility rev = Reversibility::Reversible,
                                                          std::optional<UserApproval> approval = std::nullopt) {
        StepSpec spec{StepId{1}, StepName{contract.view()}, {}, Budget{1, 0, 0}};
        spec.effects.push_back(Effect{op, space, ContentRef::of(std::move(payload)), rev, kTrusted, contract});
        return gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty, approval);
    }

    std::expected<void, MemoryError> try_record(const Claim& c, ObjectId space = kAliceSpace, PrincipalId by = kAlice) {
        auto auth = authorize("memory.record", Operation::Create, space, MemoryService::payload_for(c.id),
                              caps(space, Rights::Create, by));
        REQUIRE(auth.has_value());
        return memory.record(*auth, c, "episode");
    }

    void record(const Claim& c, ObjectId space = kAliceSpace, PrincipalId by = kAlice) {
        REQUIRE(try_record(c, space, by).has_value());
    }

    std::expected<void, MemoryError> close(ObjectId space, ObjectId payload_space, bool approve = true) {
        auto auth =
            authorize("memory.close_space", Operation::Delete, space, MemoryService::close_payload(payload_space),
                      caps(space, Rights::Delete, kAlice), Reversibility::Irreversible,
                      approve ? std::optional{UserApproval{StepId{1}, kAlice}} : std::nullopt);
        if (!auth) {
            return std::unexpected(MemoryError{MemoryError::Code::NotAuthorized});
        }
        return memory.close_space(*auth, payload_space);
    }
};

std::size_t tombstones(const AuditLog& audit) {
    std::size_t n = 0;
    for (const AuditRecord& r : audit.entries()) {
        n += r.contract.view() == "memory.forget" && r.verdict == Verdict::Committed ? 1U : 0U;
    }
    return n;
}

}  // namespace

TEST_CASE("closing a space forgets every record in it, each with its own tombstone") {
    Harness h;
    Claim inferred = episode(3, "likes tea");
    inferred.status = EpistemicStatus::ModelInferred;
    inferred.provenance.evidence_claims = {ClaimId{1}};
    h.record(episode(1, "tea"));
    h.record(episode(2, "coffee"));
    h.record(inferred);
    h.record(episode(4, "bob's"), kBobSpace, kBob);
    const std::size_t before = tombstones(h.audit);

    REQUIRE(h.close(kAliceSpace, kAliceSpace).has_value());
    CHECK(h.memory.size() == 1);  // only Bob's record is left
    CHECK(tombstones(h.audit) == before + 3);
    CHECK(h.memory.owner_of(ClaimId{4}) == kBob);
}

TEST_CASE("a closed space takes no new records and cannot be reopened") {
    Harness h;
    h.record(episode(1, "tea"));
    REQUIRE(h.close(kAliceSpace, kAliceSpace).has_value());
    auto r = h.try_record(episode(2, "later"));
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().code == MemoryError::Code::SpaceClosed);
    CHECK_FALSE(h.memory.open_space(kAliceSpace, kAlice));
    auto again = h.close(kAliceSpace, kAliceSpace);
    REQUIRE_FALSE(again.has_value());
    CHECK(again.error().code == MemoryError::Code::SpaceClosed);
}

TEST_CASE("closing needs user approval and names its space") {
    Harness h;
    h.record(episode(1, "tea"));
    CHECK_FALSE(h.close(kAliceSpace, kAliceSpace, false).has_value());
    // Authorised on Alice's space, the payload cannot point at Bob's.
    auto other = h.close(kAliceSpace, kBobSpace);
    REQUIRE_FALSE(other.has_value());
    CHECK(other.error().code == MemoryError::Code::NotAuthorized);
    CHECK(h.memory.size() == 1);
}

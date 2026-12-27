#include <optional>
#include <string>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/memory.hpp"

using namespace aios::core;
using namespace aios::services;

namespace aios::services {
/// Test-only view of Memory's private content store (M2.71).
struct MemoryContentProbe {
    static const core::ContentStore& of(const MemoryService& m) { return m.content_; }
};
}  // namespace aios::services

// A ContentRef is a hash anyone can compute, so no public API may look content up by it.
template <class M>
concept ExposesContent = requires(const M& m) { m.content(); };
static_assert(!ExposesContent<MemoryService>);

namespace {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kSpace{100};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

Claim said(std::uint64_t id, std::string object) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{1};
    c.predicate = "said";
    c.object = std::move(object);
    c.valid_from = 10;
    c.recorded_at = 10;
    c.status = EpistemicStatus::UserAsserted;
    return c;
}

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

    Host() { REQUIRE(memory.open_space(kSpace, kAlice)); }

    CapSet caps(Rights r) {
        CapSet s;
        s.add(*table.mint_root(kAlice, kSpace, r));
        return s;
    }

    Authorized<StepSpec> authorize(const char* contract, Operation op, const std::string& payload, Rights rights,
                                   Reversibility rev = Reversibility::Reversible) {
        const StepSpec spec{StepId{1},
                            StepName{contract},
                            {Effect{op, kSpace, ContentRef::of(payload), rev, kUntrusted, contract}},
                            Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, caps(rights), kPlenty,
                                  UserApproval{StepId{1}, kAlice});
        REQUIRE(auth.has_value());
        return *auth;
    }

    void record(const Claim& c) {
        REQUIRE(
            memory
                .record(authorize("memory.record", Operation::Create, MemoryService::payload_for(c.id), Rights::Create),
                        c, "episode")
                .has_value());
    }

    void forget(std::uint64_t id) {
        REQUIRE(memory
                    .forget(authorize("memory.forget", Operation::Delete, MemoryService::payload_for(ClaimId{id}),
                                      Rights::Delete, Reversibility::Irreversible),
                            ClaimId{id})
                    .has_value());
    }
};

}  // namespace

TEST_CASE("a record's content lives in the ContentStore, held once per record, and goes when forgotten") {
    Host h;
    h.record(said(1, "my pin is 4321"));
    h.record(said(2, "tea please"));
    h.record(said(3, "tea please"));  // same content: one copy, two holds
    const ContentRef secret = ContentRef::of("my pin is 4321");
    const ContentRef tea = ContentRef::of("tea please");
    CHECK(MemoryContentProbe::of(h.memory).holds(secret) == 1);
    CHECK(MemoryContentProbe::of(h.memory).holds(tea) == 2);
    CHECK(MemoryContentProbe::of(h.memory).size() == 2);
    // Reads see the content as recorded.
    const auto read = h.memory.read_own(h.caps(Rights::Read), kSpace, ClaimId{1});
    REQUIRE(read.has_value());
    CHECK(read->object == "my pin is 4321");

    h.forget(1);
    CHECK_FALSE(MemoryContentProbe::of(h.memory).contains(secret));
    h.forget(2);
    CHECK(MemoryContentProbe::of(h.memory).holds(tea) == 1);  // record 3 still holds it
    const auto still = h.memory.read_own(h.caps(Rights::Read), kSpace, ClaimId{3});
    REQUIRE(still.has_value());
    CHECK(still->object == "tea please");
}

TEST_CASE("closing a space releases every record's content") {
    Host h;
    h.record(said(1, "a"));
    h.record(said(2, "b"));
    REQUIRE(h.memory
                .close_space(h.authorize("memory.close_space", Operation::Delete, MemoryService::close_payload(kSpace),
                                         Rights::Delete, Reversibility::Irreversible),
                             kSpace)
                .has_value());
    CHECK(MemoryContentProbe::of(h.memory).size() == 0);
}

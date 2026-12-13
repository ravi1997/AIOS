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
        const StepSpec spec{StepId{1},
                            StepName{contract.view()},
                            {Effect{op, space, ContentRef::of(std::move(payload)), rev, kTrusted, contract}},
                            Budget{1, 0, 0}};
        return gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty, approval);
    }

    void record(ObjectId space, PrincipalId by, const Claim& c) {
        auto auth = authorize("memory.record", Operation::Create, space, MemoryService::payload_for(c.id),
                              caps(space, Rights::Create, by));
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "episode").has_value());
    }

    std::expected<std::vector<ExportedRecord>, MemoryError> export_with(ObjectId space, PrincipalId by,
                                                                        ObjectId payload_space) {
        auto auth = authorize("memory.export", Operation::Read, space, MemoryService::export_payload(payload_space),
                              caps(space, Rights::Read, by));
        REQUIRE(auth.has_value());
        return memory.export_space(*auth, payload_space);
    }
};

}  // namespace

TEST_CASE("export gives the owner every own record with its kind and provenance, never shared-in ones") {
    Harness h;
    Claim a = episode(1, "tea");
    h.record(kAliceSpace, kAlice, a);
    h.record(kAliceSpace, kAlice, episode(2, "coffee", 20));
    h.record(kBobSpace, kBob, episode(3, "bob's"));
    auto share =
        h.authorize("memory.share", Operation::Write, kBobSpace, MemoryService::share_payload(ClaimId{3}, kAlice),
                    caps(kBobSpace, Rights::Write | Rights::Delegate, kBob));
    REQUIRE(share.has_value());
    REQUIRE(h.memory.share(*share, ClaimId{3}, kAlice).has_value());
    h.memory.set_retention("episode", 100);

    auto got = h.export_with(kAliceSpace, kAlice, kAliceSpace);
    REQUIRE(got.has_value());
    REQUIRE(got->size() == 2);
    CHECK((*got)[0].claim.id == ClaimId{1});
    CHECK((*got)[0].claim.object == "tea");
    CHECK((*got)[0].kind == "episode");
    CHECK((*got)[0].expires_at == Instant{110});
    CHECK((*got)[1].claim.id == ClaimId{2});
}

TEST_CASE("export is an audited, single-use, authorised read of one named space") {
    Harness h;
    h.record(kAliceSpace, kAlice, episode(1, "tea"));
    const auto before = h.audit.count();
    auto auth = h.authorize("memory.export", Operation::Read, kAliceSpace, MemoryService::export_payload(kAliceSpace),
                            caps(kAliceSpace, Rights::Read, kAlice));
    REQUIRE(auth.has_value());
    CHECK(h.audit.count() > before);  // the Governor recorded the decision
    CHECK(h.audit.entries().back().contract == ContractId{"memory.export"});
    REQUIRE(h.memory.export_space(*auth, kAliceSpace).has_value());
    CHECK(h.memory.export_space(*auth, kAliceSpace).error().code == MemoryError::Code::AlreadyApplied);

    // An authorisation for one space does not export another.
    CHECK(h.export_with(kAliceSpace, kAlice, kBobSpace).error().code == MemoryError::Code::NotAuthorized);
    // Without Read on the space the Governor refuses outright.
    CHECK_FALSE(h.authorize("memory.export", Operation::Read, kAliceSpace, MemoryService::export_payload(kAliceSpace),
                            caps(kAliceSpace, Rights::Create, kAlice))
                    .has_value());
}

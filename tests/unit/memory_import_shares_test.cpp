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
constexpr PrincipalId kCarol{3};
constexpr ObjectId kSpace{100};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

Claim episode(std::uint64_t id) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{1};
    c.predicate = "ordered";
    c.object = "tea";
    c.valid_from = 10;
    c.recorded_at = 10;
    c.status = EpistemicStatus::UserAsserted;
    return c;
}

struct Spec {
    const char* contract;
    Operation op;
    std::string payload;
};

/// One host with Alice's space open; Steps may mix memory.record and memory.share effects.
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

    Authorized<StepSpec> authorize(const std::vector<Spec>& effects,
                                   Rights rights = Rights::Create | Rights::Write | Rights::Delegate | Rights::Read) {
        StepSpec spec{StepId{1}, StepName{"import"}, {}, Budget{1, 0, 0}};
        for (const auto& e : effects) {
            REQUIRE(spec.effects.try_push_back(
                Effect{e.op, kSpace, ContentRef::of(e.payload), Reversibility::Reversible, kUntrusted, e.contract}));
        }
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, caps(rights), kPlenty,
                                  UserApproval{StepId{1}, kAlice});
        REQUIRE(auth.has_value());
        return *auth;
    }

    static Spec record_of(ClaimId id) { return {"memory.record", Operation::Create, MemoryService::payload_for(id)}; }
    static Spec share_of(ClaimId id, PrincipalId with, std::optional<Instant> until = std::nullopt) {
        return {"memory.share", Operation::Write, MemoryService::share_payload(id, with, until)};
    }

    void record(ClaimId id) { REQUIRE(memory.record(authorize({record_of(id)}), episode(id.v), "episode")); }
    void share(ClaimId id, PrincipalId with, std::optional<Instant> until = std::nullopt) {
        REQUIRE(memory.share(authorize({share_of(id, with, until)}), id, with, until));
    }

    std::vector<ExportedRecord> exported() {
        auto got = memory.export_space(
            authorize({{"memory.export", Operation::Read, MemoryService::export_payload(kSpace)}}), kSpace);
        REQUIRE(got.has_value());
        return *got;
    }

    bool visible_to(PrincipalId who, ClaimId id, Instant now) {
        const auto listed = memory.list(caps(Rights::Read), kSpace);
        REQUIRE(listed.has_value());
        for (const auto& r : *listed) {
            if (r.id == id) {
                for (std::size_t i = 0; i < r.shared_with.size(); ++i) {
                    if (r.shared_with[i] == who) {
                        return !r.shared_until[i] || now < *r.shared_until[i];
                    }
                }
            }
        }
        return false;
    }
};

}  // namespace

TEST_CASE("export lists each record's grants by grantee, with their end times") {
    Host h;
    h.record(ClaimId{1});
    h.record(ClaimId{2});
    h.share(ClaimId{1}, kCarol, Instant{50});
    h.share(ClaimId{1}, kBob);
    const auto bundle = h.exported();
    REQUIRE(bundle.size() == 2);
    CHECK(bundle[0].shares == std::vector<ExportedGrant>{{kBob, std::nullopt}, {kCarol, Instant{50}}});
    CHECK(bundle[1].shares.empty());
}

TEST_CASE("import restores a grant only under its own memory.share effect") {
    Host from;
    from.record(ClaimId{1});
    from.share(ClaimId{1}, kBob, Instant{50});
    const auto bundle = from.exported();

    SUBCASE("with the share effect the grant comes back, end time included") {
        Host to;
        const auto got = to.memory.import_bundle(
            to.authorize({Host::record_of(ClaimId{1}), Host::share_of(ClaimId{1}, kBob, Instant{50})}), kSpace, bundle);
        REQUIRE(got.has_value());
        CHECK(to.visible_to(kBob, ClaimId{1}, 49));
        CHECK_FALSE(to.visible_to(kBob, ClaimId{1}, 50));
        CHECK(to.exported()[0].shares == bundle[0].shares);
    }
    SUBCASE("without it nothing is recorded") {
        Host to;
        CHECK(to.memory.import_bundle(to.authorize({Host::record_of(ClaimId{1})}), kSpace, bundle).error().code ==
              MemoryError::Code::NotAuthorized);
        CHECK(to.memory.size() == 0);
    }
    SUBCASE("a share effect for a longer grant does not restore a shorter one") {
        Host to;
        CHECK(to.memory
                  .import_bundle(to.authorize({Host::record_of(ClaimId{1}), Host::share_of(ClaimId{1}, kBob)}), kSpace,
                                 bundle)
                  .error()
                  .code == MemoryError::Code::NotAuthorized);
        CHECK(to.memory.size() == 0);
    }
}

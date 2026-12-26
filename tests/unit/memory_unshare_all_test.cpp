#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/plan.hpp"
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

TEST_CASE("unshare_all_plan drops every grant to one principal, kCapacity records to a Step, each audited") {
    Host h;
    constexpr std::uint64_t kRecords = EffectSet::kCapacity + 2;
    for (std::uint64_t id = 1; id <= kRecords; ++id) {
        h.record(ClaimId{id});
        h.share(ClaimId{id}, kBob, id % 2 == 0 ? std::optional<Instant>{Instant{50}} : std::nullopt);
    }
    h.share(ClaimId{1}, kCarol);
    h.record(ClaimId{100});  // shared with no one

    const auto planned = h.memory.unshare_all_plan(h.caps(Rights::Read), kSpace, kBob, GoalId{9}, StepId{40});
    REQUIRE(planned.has_value());
    CHECK(planned->plan.goal == GoalId{9});
    REQUIRE(planned->plan.steps.size() == 2);
    CHECK(planned->plan.edges.empty());
    CHECK(planned->plan.steps[0].effects.size() == EffectSet::kCapacity);
    CHECK(planned->plan.steps[1].id == StepId{41});
    CHECK(planned->records[1] == std::vector{ClaimId{kRecords - 1}, ClaimId{kRecords}});
    CHECK(well_formed(planned->plan));

    for (std::size_t s = 0; s < planned->plan.steps.size(); ++s) {
        auto auth = h.gov.authorize(Proposal<StepSpec>{planned->plan.steps[s], {}, {}, kTrusted, {}, JudgeId{1}},
                                    h.caps(Rights::Read | Rights::Write | Rights::Delegate), kPlenty);
        REQUIRE(auth.has_value());
        for (const ClaimId id : planned->records[s]) {
            REQUIRE(h.memory.unshare(*auth, id, kBob).has_value());
        }
    }
    for (std::uint64_t id = 1; id <= kRecords; ++id) {
        CHECK_FALSE(h.visible_to(kBob, ClaimId{id}, 10));
    }
    CHECK(h.visible_to(kCarol, ClaimId{1}, 10));
    const auto again = h.memory.unshare_all_plan(h.caps(Rights::Read), kSpace, kBob, GoalId{9}, StepId{40});
    REQUIRE(again.has_value());
    CHECK(again->plan.steps.empty());
}

TEST_CASE("unshare_all_plan needs Read on a known space") {
    Host h;
    CHECK(h.memory.unshare_all_plan(h.caps(Rights::Write), kSpace, kBob, GoalId{9}, StepId{40}).error().code ==
          MemoryError::Code::MissingCapability);
    CHECK(h.memory.unshare_all_plan(h.caps(Rights::Read), ObjectId{999}, kBob, GoalId{9}, StepId{40}).error().code ==
          MemoryError::Code::UnknownSpace);
}

#include "aios/sim/unshare_all_runner.hpp"

#include <span>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/plan.hpp"
#include "aios/services/memory.hpp"

using namespace aios::core;
using namespace aios::services;
using aios::sim::UnshareAllRunner;
using RunError = UnshareAllRunner::RunError;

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

/// A sink that can start failing, to exhaust the audit log.
struct SwitchSink final : AuditSink {
    bool ok{true};
    [[nodiscard]] bool write(std::span<const AuditRecord> /*records*/) noexcept override { return ok; }
};

/// One host with Alice's space open; Steps may mix memory.record and memory.share effects.
struct Host {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(MemoryService::register_contracts(r));
        return r;
    }();
    CapTable table;
    SwitchSink sink;
    AuditLog audit{sink};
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

    void forget(ClaimId id) {
        REQUIRE(memory.forget(authorize({{"memory.forget", Operation::Delete, MemoryService::payload_for(id)}},
                                        Rights::Delete | Rights::Read),
                              id));
    }

    UnshareAllRunner runner() {
        return UnshareAllRunner{gov, contracts, memory, caps(Rights::Read | Rights::Write | Rights::Delegate)};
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

TEST_CASE("the unshare-all runner drops every grant to one principal, Step by Step, each record audited") {
    Host h;
    constexpr std::uint64_t kRecords = EffectSet::kCapacity + 2;
    for (std::uint64_t id = 1; id <= kRecords; ++id) {
        h.record(ClaimId{id});
        h.share(ClaimId{id}, kBob);
    }
    h.share(ClaimId{1}, kCarol);
    UnshareAllRunner run = h.runner();
    CHECK(run.run_next().error() == RunError::NothingToRun);
    REQUIRE(run.start(kSpace, kBob, GoalId{9}, StepId{40}).has_value());
    CHECK(run.pending_records().size() == kRecords);
    CHECK(run.next_step() == StepId{40});
    // Unsharing is Reversible: the default policy needs no approval, but a wrong one is refused.
    CHECK(run.run_next(UserApproval{StepId{41}, kAlice}).error() == RunError::WrongApproval);
    const std::size_t audited = h.audit.entries().size();
    REQUIRE(run.run_next().has_value());
    REQUIRE(run.run_next(UserApproval{StepId{41}, kAlice}).has_value());
    CHECK(run.done());
    CHECK(run.pending_records().empty());
    // One Governor record per effect of each Step; Memory adds nothing it did not authorise.
    CHECK(h.audit.entries().size() >= audited + kRecords);
    for (std::uint64_t id = 1; id <= kRecords; ++id) {
        CHECK_FALSE(h.visible_to(kBob, ClaimId{id}, 10));
    }
    CHECK(h.visible_to(kCarol, ClaimId{1}, 10));
}

TEST_CASE("the unshare-all runner stops at the first record Memory refuses") {
    Host h;
    for (std::uint64_t id = 1; id <= 3; ++id) {
        h.record(ClaimId{id});
        h.share(ClaimId{id}, kBob);
    }
    UnshareAllRunner run = h.runner();
    REQUIRE(run.start(kSpace, kBob, GoalId{9}, StepId{40}).has_value());
    h.forget(ClaimId{2});  // after planning
    CHECK(run.run_next().error() == RunError::Refused);
    REQUIRE(run.refusal().has_value());
    CHECK_FALSE(h.visible_to(kBob, ClaimId{1}, 10));  // dropped before the refusal
    CHECK(h.visible_to(kBob, ClaimId{3}, 10));
    CHECK(run.pending_records() == std::vector{ClaimId{2}, ClaimId{3}});
    CHECK_FALSE(run.done());
    CHECK(run.run_next().error() == RunError::NothingToRun);

    CHECK(run.start(ObjectId{999}, kBob, GoalId{9}, StepId{40}).error().code == MemoryError::Code::UnknownSpace);
}

TEST_CASE("start reports the Governor's preflight denial, not PlanTooLarge, and drops nothing") {
    Host h;
    h.record(ClaimId{1});
    h.share(ClaimId{1}, kBob);
    // Read is enough to plan but not to unshare.
    UnshareAllRunner reader{h.gov, h.contracts, h.memory, h.caps(Rights::Read)};
    const auto denied = reader.start(kSpace, kBob, GoalId{9}, StepId{40});
    REQUIRE_FALSE(denied.has_value());
    CHECK(denied.error().code == MemoryError::Code::MissingCapability);
    REQUIRE(reader.denial().has_value());
    CHECK(reader.denial()->reason == DenialReason::MissingCapability);
    CHECK(reader.run_next().error() == RunError::NothingToRun);
    CHECK(h.visible_to(kBob, ClaimId{1}, 10));

    h.sink.ok = false;
    UnshareAllRunner run = h.runner();
    const auto exhausted = run.start(kSpace, kBob, GoalId{9}, StepId{40});
    REQUIRE_FALSE(exhausted.has_value());
    CHECK(exhausted.error().code == MemoryError::Code::AuditUnavailable);
    CHECK(run.run_next().error() == RunError::NothingToRun);
    CHECK(h.visible_to(kBob, ClaimId{1}, 10));
}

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
using Code = MemoryError::Code;

Claim episode(std::uint64_t id, Label label = kTrusted) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{1};
    c.predicate = "ordered";
    c.object = "tea";
    c.recorded_at = 10;
    c.status = EpistemicStatus::UserAsserted;
    c.label = label;
    return c;
}

Claim inference(std::uint64_t id, std::vector<ClaimId> cites) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{1};
    c.predicate = "prefers";
    c.object = "tea";
    c.recorded_at = 20;
    c.status = EpistemicStatus::ModelInferred;
    c.confidence = 0.9F;
    c.label = kTrusted;  // whatever the Judge claimed, an inference is stored as untrusted
    c.provenance.evidence_claims = std::move(cites);
    return c;
}

struct Harness {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(MemoryService::register_contracts(r));
        return r;
    }();
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    MemoryService memory{audit, gov, table, aios::test::kMemorySecret};

    Harness() {
        REQUIRE(memory.open_space(kAliceSpace, kAlice));
        REQUIRE(memory.open_space(kBobSpace, kBob));
    }

    CapSet held(ObjectId space, PrincipalId who, Rights r) {
        CapSet set;
        set.add(*table.mint_root(who, space, r));
        return set;
    }

    Authorized<StepSpec> auth(const char* contract, Operation op, ObjectId space, PrincipalId who,
                              const std::string& payload, Rights r) {
        const Effect e{op, space, ContentRef::of(payload), Reversibility::Reversible, kTrusted, contract};
        StepSpec spec{StepId{1}, contract, {e}, Budget{1, 0, 0}};
        auto a = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held(space, who, r), kPlenty,
                               UserApproval{StepId{1}, who});
        REQUIRE(a.has_value());
        return *a;
    }

    std::expected<void, MemoryError> record(ObjectId space, PrincipalId who, const Claim& c,
                                            std::string kind = "episode") {
        return memory.record(
            auth("memory.record", Operation::Create, space, who, MemoryService::payload_for(c.id), Rights::Create), c,
            std::move(kind));
    }
};

}  // namespace

TEST_CASE("a model inference is recorded only when it cites the owner's own episodes") {
    Harness h;
    REQUIRE(h.record(kAliceSpace, kAlice, episode(1)).has_value());
    REQUIRE(h.record(kAliceSpace, kAlice, episode(2, kUntrusted)).has_value());

    CHECK(h.record(kAliceSpace, kAlice, inference(10, {}), "preference").error().code == Code::UncitedInference);
    CHECK(h.record(kAliceSpace, kAlice, inference(10, {ClaimId{1}, ClaimId{99}}), "preference").error().code ==
          Code::UnknownEvidence);

    REQUIRE(h.record(kAliceSpace, kAlice, inference(10, {ClaimId{1}, ClaimId{2}}), "preference").has_value());
    auto got = h.memory.read_own(h.held(kAliceSpace, kAlice, Rights::Read), kAliceSpace, ClaimId{10});
    REQUIRE(got.has_value());
    CHECK(got->label.tainted());
    CHECK(got->label == got->label.join(episode(2, kUntrusted).label));
    CHECK(got->provenance.evidence_claims == std::vector<ClaimId>{ClaimId{1}, ClaimId{2}});
}

TEST_CASE("an inference cannot cite another principal's records, shared or not") {
    Harness h;
    REQUIRE(h.record(kBobSpace, kBob, episode(1)).has_value());
    CHECK(h.record(kAliceSpace, kAlice, inference(10, {ClaimId{1}}), "preference").error().code ==
          Code::UnknownEvidence);

    REQUIRE(h.memory
                .share(h.auth("memory.share", Operation::Write, kBobSpace, kBob,
                              MemoryService::share_payload(ClaimId{1}, kAlice), Rights::Write | Rights::Delegate),
                       ClaimId{1}, kAlice)
                .has_value());
    CHECK(h.record(kAliceSpace, kAlice, inference(10, {ClaimId{1}}), "preference").error().code ==
          Code::UnknownEvidence);
}

TEST_CASE("a forgotten episode can no longer support a new inference") {
    Harness h;
    REQUIRE(h.record(kAliceSpace, kAlice, episode(1)).has_value());
    REQUIRE(h.memory
                .forget(h.auth("memory.forget", Operation::Delete, kAliceSpace, kAlice,
                               MemoryService::payload_for(ClaimId{1}), Rights::Delete),
                        ClaimId{1})
                .has_value());
    CHECK(h.record(kAliceSpace, kAlice, inference(10, {ClaimId{1}}), "preference").error().code ==
          Code::UnknownEvidence);
}

TEST_CASE("forgetting an episode forgets the inferences that cite it, each with its own tombstone") {
    Harness h;
    REQUIRE(h.record(kAliceSpace, kAlice, episode(1)).has_value());
    REQUIRE(h.record(kAliceSpace, kAlice, episode(2)).has_value());
    REQUIRE(h.record(kAliceSpace, kAlice, inference(10, {ClaimId{1}, ClaimId{2}}), "preference").has_value());
    REQUIRE(
        h.record(kAliceSpace, kAlice, inference(11, {ClaimId{10}}), "preference").has_value());  // cites an inference
    REQUIRE(h.record(kAliceSpace, kAlice, inference(12, {ClaimId{2}}), "preference").has_value());  // not from 1
    const std::size_t before = h.audit.entries().size();

    REQUIRE(h.memory
                .forget(h.auth("memory.forget", Operation::Delete, kAliceSpace, kAlice,
                               MemoryService::payload_for(ClaimId{1}), Rights::Delete),
                        ClaimId{1})
                .has_value());
    CHECK_FALSE(h.memory.owner_of(ClaimId{1}).has_value());
    CHECK_FALSE(h.memory.owner_of(ClaimId{10}).has_value());
    CHECK_FALSE(h.memory.owner_of(ClaimId{11}).has_value());
    CHECK(h.memory.owner_of(ClaimId{2}) == kAlice);
    CHECK(h.memory.owner_of(ClaimId{12}) == kAlice);

    // Three tombstones (1, 10, 11), each naming its own record.
    std::size_t tombstones = 0;
    for (std::size_t i = before; i < h.audit.entries().size(); ++i) {
        const AuditRecord& r = h.audit.entries()[i];
        if (r.contract == ContractId{"memory.forget"} && r.verdict == Verdict::Committed &&
            r.effective == Reversibility::Irreversible) {
            ++tombstones;
        }
    }
    CHECK(tombstones == 3);
}

TEST_CASE("retention that erases an episode also erases what was inferred from it") {
    Harness h;
    h.memory.set_retention("episode", 5);
    REQUIRE(h.record(kAliceSpace, kAlice, episode(1)).has_value());
    REQUIRE(h.record(kAliceSpace, kAlice, inference(10, {ClaimId{1}}), "preference").has_value());
    CHECK(h.memory.expire(15) == 1);  // counts records whose own retention ran out
    CHECK_FALSE(h.memory.owner_of(ClaimId{10}).has_value());
}

#include <algorithm>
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

Claim inference(std::uint64_t id, std::vector<ClaimId> evidence) {
    Claim c = episode(id, "tea", 20);
    c.predicate = "prefers";
    c.status = EpistemicStatus::ModelInferred;
    c.provenance.evidence_claims = std::move(evidence);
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

    Host() { REQUIRE(memory.open_space(kSpace, kAlice)); }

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

    std::vector<ExportedRecord> exported() {
        auto got = memory.export_space(
            authorize("memory.export", Operation::Read, {MemoryService::export_payload(kSpace)}, Rights::Read), kSpace);
        REQUIRE(got.has_value());
        return *got;
    }
};

}  // namespace

TEST_CASE("an exported space imports on another host, inferences after their evidence") {
    Host from;
    from.record(episode(1, "tea"));
    from.record(episode(2, "tea"));
    from.record(inference(3, {ClaimId{1}, ClaimId{2}}), "preference");
    auto bundle = from.exported();
    std::ranges::reverse(bundle);  // the inference first: import must still order it last

    Host to;
    const auto got = to.memory.import_bundle(to.import_auth({ClaimId{1}, ClaimId{2}, ClaimId{3}}), kSpace, bundle);
    REQUIRE(got.has_value());
    CHECK(*got == 3);
    const auto pref = to.memory.read_own(to.caps(Rights::Read), kSpace, ClaimId{3});
    REQUIRE(pref.has_value());
    CHECK(pref->label.tainted());
    CHECK(pref->owner == kAlice);
    const auto listed = to.memory.list(to.caps(Rights::Read), kSpace);
    REQUIRE(listed.has_value());
    CHECK(listed->at(2).kind == "preference");
}

TEST_CASE("import checks every record before recording any") {
    Host from;
    from.record(episode(1, "tea"));
    from.record(episode(2, "tea"));
    from.record(inference(3, {ClaimId{1}}), "preference");
    const auto bundle = from.exported();

    SUBCASE("a record the Step does not authorise") {
        Host to;
        CHECK(to.memory.import_bundle(to.import_auth({ClaimId{1}, ClaimId{2}}), kSpace, bundle).error().code ==
              MemoryError::Code::NotAuthorized);
        CHECK(to.memory.size() == 0);
    }
    SUBCASE("an inference whose evidence is not in the bundle or the space") {
        Host to;
        const std::vector<ExportedRecord> partial{bundle[1], bundle[2]};
        CHECK(to.memory.import_bundle(to.import_auth({ClaimId{2}, ClaimId{3}}), kSpace, partial).error().code ==
              MemoryError::Code::UnknownEvidence);
        CHECK(to.memory.size() == 0);
    }
    SUBCASE("an id the space already holds") {
        Host to;
        to.record(episode(2, "coffee"));
        CHECK(to.memory.import_bundle(to.import_auth({ClaimId{1}, ClaimId{2}, ClaimId{3}}), kSpace, bundle)
                  .error()
                  .code == MemoryError::Code::DuplicateId);
        CHECK(to.memory.size() == 1);
    }
}

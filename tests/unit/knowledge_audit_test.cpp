#include <span>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr ObjectId kScope{7};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

struct SwitchSink final : AuditSink {
    bool ok{true};
    [[nodiscard]] bool write(std::span<const AuditRecord> /*records*/) noexcept override { return ok; }
};

}  // namespace

TEST_CASE("a Knowledge write after the audit log is exhausted reports AuditUnavailable and changes nothing") {
    ContractRegistry contracts = ContractRegistry::builtin();
    REQUIRE(KnowledgeService::register_contracts(contracts));
    CapTable table;
    SwitchSink sink;
    AuditLog audit{sink};
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};
    CapSet caps;
    caps.add(*table.mint_root(kUser, kScope, Rights::Create | Rights::Read));

    Claim c{};
    c.id = ClaimId{1};
    c.subject = ObjectId{1};
    c.predicate = "colour";
    c.object = "red";
    c.recorded_at = 10;
    c.status = EpistemicStatus::UserAsserted;
    const Effect e{Operation::Create,         kScope,   ContentRef::of(KnowledgeService::payload_for(c.id)),
                   Reversibility::Reversible, kTrusted, "knowledge.assert"};
    auto auth = gov.authorize(
        Proposal<StepSpec>{StepSpec{StepId{1}, "assert", {e}, Budget{1, 0, 0}}, {}, {}, kTrusted, {}, JudgeId{1}}, caps,
        kPlenty);
    REQUIRE(auth.has_value());

    sink.ok = false;
    (void)gov.authorize(
        Proposal<StepSpec>{StepSpec{StepId{2}, "x", {}, Budget{1, 0, 0}}, {}, {}, kTrusted, {}, JudgeId{1}}, caps,
        kPlenty);
    REQUIRE(audit.exhausted());

    CHECK(knowledge.assert_claim(*auth, c).error().code == KnowledgeError::Code::AuditUnavailable);
    CHECK(knowledge.query(caps, kScope, {}, AsOf{.valid_at = 10, .known_at = 10})->empty());
}

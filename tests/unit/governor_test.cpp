#include "aios/core/governor.hpp"

#include <span>
#include <type_traits>

#include <doctest/doctest.h>

using namespace aios::core;

namespace {

constexpr ObjectId kDoc{1};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

const ContractRegistry kContracts = ContractRegistry::builtin();

ContractId contract_for(Operation op) {
    switch (op) {
        case Operation::Read: return "object.read";
        case Operation::Create: return "object.create";
        case Operation::Write: return "object.write";
        case Operation::Delete: return "object.delete";
        case Operation::Send: return "mail.send";
        case Operation::Export: return "data.export";
    }
    return "";
}

Proposal<StepSpec> propose(Operation op, Reversibility rev, Label arg = kTrusted, Label evidence = kTrusted) {
    StepSpec spec{
        StepId{1}, "test", {Effect{op, kDoc, ContentRef::of("payload"), rev, arg, contract_for(op)}}, Budget{10, 0, 0}};
    return Proposal<StepSpec>{spec, {}, {}, evidence, {}, JudgeId{1}};
}

CapTable& test_table() {
    static CapTable table;
    return table;
}

CapSet caps(Rights r) {
    CapSet set;
    set.add(*test_table().mint_root(kUser, kDoc, r));
    return set;
}

}  // namespace

// The type-level boundary between proposing and acting.
static_assert(!std::is_constructible_v<Authorized<StepSpec>, Proposal<StepSpec>>);
static_assert(!std::is_convertible_v<Proposal<StepSpec>, Authorized<StepSpec>>);
static_assert(!std::is_default_constructible_v<Authorized<StepSpec>>);

TEST_CASE("governor allows a covered, reversible, trusted step") {
    AuditLog log;
    Governor gov{Policy{}, kContracts, test_table(), log};
    auto result = gov.authorize(propose(Operation::Write, Reversibility::Reversible), caps(Rights::Write), kPlenty);
    REQUIRE(result.has_value());
    CHECK(result->value().name == "test");
    CHECK(log.entries().size() == 1);
}

TEST_CASE("version guards are accepted only for object-store contracts that enforce them") {
    AuditLog log;
    Governor gov{Policy{}, kContracts, test_table(), log};

    auto object = propose(Operation::Write, Reversibility::Reversible);
    REQUIRE(gov.authorize(object, caps(Rights::Write), kPlenty).has_value());
    const auto unguarded_digest = log.entries().back().effects;
    object.value.effects.front().expected_version =
        VersionPrecondition::matching(Sha256::hash("current"));
    CHECK(gov.authorize(object, caps(Rights::Write), kPlenty).has_value());
    CHECK(log.entries().back().effects != unguarded_digest);

    auto malformed = propose(Operation::Write, Reversibility::Reversible);
    malformed.value.effects.front().expected_version.version = Sha256::hash("orphan digest");
    auto malformed_denied = gov.authorize(malformed, caps(Rights::Write), kPlenty);
    REQUIRE_FALSE(malformed_denied.has_value());
    CHECK(malformed_denied.error().reason == DenialReason::ContractMismatch);

    auto service = propose(Operation::Write, Reversibility::Reversible);
    service.value.effects.front().contract = "tunable.set";
    service.value.effects.front().expected_version =
        VersionPrecondition::matching(Sha256::hash("impossible"));
    auto service_denied = gov.authorize(service, caps(Rights::Write), kPlenty);
    REQUIRE_FALSE(service_denied.has_value());
    CHECK(service_denied.error().reason == DenialReason::ContractMismatch);

    auto external = propose(Operation::Send, Reversibility::Irreversible);
    external.value.effects.front().expected_version = VersionPrecondition::missing();
    auto external_denied = gov.authorize(
        external, caps(Rights::Send), kPlenty, UserApproval{StepId{1}, kUser});
    REQUIRE_FALSE(external_denied.has_value());
    CHECK(external_denied.error().reason == DenialReason::ContractMismatch);
}

TEST_CASE("an authorised Step is a private copy the proposer can no longer change") {
    AuditLog log;
    Governor gov{Policy{}, kContracts, test_table(), log};
    auto proposal = propose(Operation::Write, Reversibility::Reversible);
    Effect& kept = proposal.value.effects.front();  // a reference the proposer holds on to
    auto result = gov.authorize(std::move(proposal), caps(Rights::Write), kPlenty);
    REQUIRE(result.has_value());
    kept.payload = ContentRef::of("swapped after approval");  // NOLINT(bugprone-use-after-move): the attack under test
    CHECK(result->value().effects.front().payload == ContentRef::of("payload"));
}

TEST_CASE("governor denies an effect without a capability") {
    AuditLog log;
    Governor gov{Policy{}, kContracts, test_table(), log};
    auto result = gov.authorize(propose(Operation::Delete, Reversibility::Reversible), caps(Rights::Write), kPlenty);
    REQUIRE_FALSE(result.has_value());
    CHECK(result.error().reason == DenialReason::MissingCapability);
    CHECK(log.entries().size() == 1);  // denials are audited too
}

TEST_CASE("governor denies a step over budget") {
    AuditLog log;
    Governor gov{Policy{}, kContracts, test_table(), log};
    auto result =
        gov.authorize(propose(Operation::Write, Reversibility::Reversible), caps(Rights::Write), Budget{1, 0, 0});
    REQUIRE_FALSE(result.has_value());
    CHECK(result.error().reason == DenialReason::OverBudget);
}

TEST_CASE("irreversible effects need user approval") {
    AuditLog log;
    Governor gov{Policy{}, kContracts, test_table(), log};
    auto p = propose(Operation::Send, Reversibility::Irreversible);

    auto denied = gov.authorize(p, caps(Rights::Send), kPlenty);
    REQUIRE_FALSE(denied.has_value());
    CHECK(denied.error().reason == DenialReason::NeedsApproval);

    auto approved = gov.authorize(p, caps(Rights::Send), kPlenty, UserApproval{StepId{1}, kUser});
    CHECK(approved.has_value());

    auto wrong_step = gov.authorize(p, caps(Rights::Send), kPlenty, UserApproval{StepId{2}, kUser});
    CHECK_FALSE(wrong_step.has_value());
}

TEST_CASE("high model confidence never skips approval") {
    AuditLog log;
    Governor gov{Policy{}, kContracts, test_table(), log};
    auto p = propose(Operation::Send, Reversibility::Irreversible);
    p.confidence = 1.0F;
    CHECK_FALSE(gov.authorize(p, caps(Rights::Send), kPlenty).has_value());
}

TEST_CASE("tainted arguments or evidence reaching a sink require approval") {
    AuditLog log;
    Policy policy;
    policy.auto_approve_up_to = Reversibility::Irreversible;  // only taint can stop these
    Governor gov{policy, kContracts, test_table(), log};
    policy.standing_grants.push_back(StandingGrant{"mail.send", {ContentRef::of("payload")}});
    Governor granted{policy, kContracts, test_table(), log};
    CHECK(granted.authorize(propose(Operation::Send, Reversibility::Irreversible), caps(Rights::Send), kPlenty)
              .has_value());
    CHECK_FALSE(
        granted
            .authorize(propose(Operation::Send, Reversibility::Irreversible, kUntrusted), caps(Rights::Send), kPlenty)
            .has_value());
    CHECK_FALSE(granted
                    .authorize(propose(Operation::Send, Reversibility::Irreversible, kTrusted, kUntrusted),
                               caps(Rights::Send), kPlenty)
                    .has_value());
    CHECK_FALSE(
        gov.authorize(propose(Operation::Send, Reversibility::Irreversible), caps(Rights::Send), kPlenty).has_value());
}

TEST_CASE("a proposal cannot understate how reversible an effect is") {
    AuditLog log;
    Governor gov{Policy{}, kContracts, test_table(), log};
    // The judge claims sending mail is Pure; the contract floor says Irreversible.
    auto p = propose(Operation::Send, Reversibility::Pure);
    auto result = gov.authorize(p, caps(Rights::Send), kPlenty);
    REQUIRE_FALSE(result.has_value());
    CHECK(result.error().reason == DenialReason::NeedsApproval);
}

namespace {
class SwitchSink final : public AuditSink {
public:
    bool fail = false;
    [[nodiscard]] bool write(std::span<const AuditRecord> /*records*/) noexcept override { return !fail; }
};
}  // namespace

TEST_CASE("revalidate fails closed once the audit log is exhausted, except for read-only Steps") {
    SwitchSink sink;
    AuditLog log{sink};
    Governor gov{Policy{}, kContracts, test_table(), log};
    auto write = gov.authorize(propose(Operation::Write, Reversibility::Reversible), caps(Rights::Write), kPlenty);
    auto read = gov.authorize(propose(Operation::Read, Reversibility::Pure), caps(Rights::Read), kPlenty);
    REQUIRE(write.has_value());
    REQUIRE(read.has_value());
    CHECK(gov.revalidate(*write));
    CHECK_FALSE(gov.audit_exhausted());

    sink.fail = true;
    CHECK_FALSE(gov.authorize(propose(Operation::Write, Reversibility::Reversible), caps(Rights::Write), kPlenty));
    REQUIRE(log.exhausted());
    CHECK(gov.audit_exhausted());

    CHECK_FALSE(gov.revalidate(*write));  // its capability is still live
    CHECK(gov.revalidate(*read));
}

TEST_CASE("an authorisation can be consumed once") {
    AuditLog log;
    Governor gov{Policy{}, kContracts, test_table(), log};
    auto a = gov.authorize(propose(Operation::Write, Reversibility::Reversible), caps(Rights::Write), kPlenty);
    auto b = gov.authorize(propose(Operation::Write, Reversibility::Reversible), caps(Rights::Write), kPlenty);
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    CHECK(gov.consume(*a));
    CHECK_FALSE(gov.consume(*a));
    const auto copy = *a;  // NOLINT(performance-unnecessary-copy-initialization): a copy is the same authorisation
    CHECK_FALSE(gov.consume(copy));
    CHECK(gov.consume(*b));
}

static_assert(!std::is_copy_constructible_v<Governor>);

TEST_CASE("only the Governor that minted an authorisation can consume it, even on a shared log") {
    AuditLog log;
    Governor first{Policy{}, kContracts, test_table(), log};
    Governor second{Policy{}, kContracts, test_table(), log};
    auto a = first.authorize(propose(Operation::Write, Reversibility::Reversible), caps(Rights::Write), kPlenty);
    REQUIRE(a.has_value());
    CHECK_FALSE(second.consume(*a));
    CHECK(first.consume(*a));
    CHECK_FALSE(second.consume(*a));
}

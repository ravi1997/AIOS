#include "aios/core/service_contract.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"

using namespace aios::core;

namespace {

constexpr ObjectId kDoc{1};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

Proposal<StepSpec> propose(Effect effect) {
    return Proposal<StepSpec>{
        StepSpec{StepId{1}, "t", {std::move(effect)}, Budget{}}, {}, {}, kTrusted, {}, JudgeId{1}};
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

TEST_CASE("builtin registry describes the simulator's services") {
    const auto reg = ContractRegistry::builtin();
    const auto* send = reg.find("mail.send");
    REQUIRE(send != nullptr);
    CHECK(send->effect == EffectClass::External);
    CHECK(send->floor == Reversibility::Irreversible);
    CHECK(send->required == Rights::Send);
    CHECK(std::ranges::all_of(send->args, [](const ArgSpec& a) { return a.sink; }));

    const auto* write = reg.find("object.write");
    REQUIRE(write != nullptr);
    CHECK(write->effect == EffectClass::WriteLocal);
    CHECK(write->inverse.has_value());

    CHECK(reg.find("no.such.op") == nullptr);
}

TEST_CASE("contract ids are unique") {
    auto reg = ContractRegistry::builtin();
    const auto before = reg.size();
    ServiceContract dup;
    dup.id = "mail.send";
    dup.effect = EffectClass::ReadLocal;
    CHECK_FALSE(reg.add(dup));
    CHECK(reg.size() == before);
    CHECK(reg.find("mail.send")->effect == EffectClass::External);
}

TEST_CASE("unreviewed external tools get the most conservative contract") {
    const auto c = external_tool_contract("mcp.weather.lookup", {"city", "units"}, Rights::Send);
    CHECK(c.effect == EffectClass::External);
    CHECK(c.floor == Reversibility::Irreversible);
    REQUIRE(c.args.size() == 2);
    CHECK(std::ranges::all_of(c.args, [](const ArgSpec& a) { return a.sink; }));
    CHECK_FALSE(c.inverse.has_value());
}

TEST_CASE("governor denies effects whose contract is unknown") {
    AuditLog log;
    const auto reg = ContractRegistry::builtin();
    Governor gov{Policy{}, reg, test_table(), log};
    auto r = gov.authorize(
        propose(Effect{Operation::Write, kDoc, ContentRef::of("x"), Reversibility::Reversible, kTrusted, "nope"}),
        caps(Rights::Write), kPlenty);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().reason == DenialReason::UnknownContract);
}

TEST_CASE("governor takes required rights from the contract") {
    AuditLog log;
    auto reg = ContractRegistry::builtin();
    // A contract that needs Write and Delete to overwrite in place.
    reg.add(ServiceContract{"object.replace",
                            SemVer{1, 0, 0},
                            {},
                            EffectClass::WriteLocal,
                            Reversibility::Reversible,
                            Rights::Write | Rights::Delete,
                            Budget{},
                            std::nullopt});
    Governor gov{Policy{}, reg, test_table(), log};
    const Effect e{Operation::Write, kDoc, ContentRef::of("x"), Reversibility::Reversible, kTrusted, "object.replace"};
    CHECK_FALSE(gov.authorize(propose(e), caps(Rights::Write), kPlenty).has_value());
    CHECK(gov.authorize(propose(e), caps(Rights::Write | Rights::Delete), kPlenty).has_value());
}

TEST_CASE("the contract floor overrides an understated reversibility class") {
    AuditLog log;
    const auto reg = ContractRegistry::builtin();
    Governor gov{Policy{}, reg, test_table(), log};
    auto r = gov.authorize(
        propose(Effect{Operation::Send, kDoc, ContentRef::of("x"), Reversibility::Pure, kTrusted, "mail.send"}),
        caps(Rights::Send), kPlenty);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().reason == DenialReason::NeedsApproval);
}

TEST_CASE("a primitive that does not match its contract is denied") {
    AuditLog log;
    const auto reg = ContractRegistry::builtin();
    Governor gov{Policy{}, reg, test_table(), log};
    // Claims to be a local write but actually exports.
    auto r = gov.authorize(propose(Effect{Operation::Export, kDoc, ContentRef::of("x"), Reversibility::Reversible,
                                          kTrusted, "object.write"}),
                           caps(Rights::Write | Rights::Export), kPlenty);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().reason == DenialReason::ContractMismatch);
}

TEST_CASE("privileged contracts are never authorized for a proposal") {
    AuditLog log;
    auto reg = ContractRegistry::builtin();
    reg.add(ServiceContract{"policy.set",
                            SemVer{1, 0, 0},
                            {},
                            EffectClass::Privileged,
                            Reversibility::Reversible,
                            Rights::Write,
                            Budget{},
                            std::nullopt});
    Governor gov{Policy{}, reg, test_table(), log};
    auto r = gov.authorize(
        propose(Effect{Operation::Write, kDoc, ContentRef::of("x"), Reversibility::Reversible, kTrusted, "policy.set"}),
        caps(Rights::Write), kPlenty, UserApproval{StepId{1}, kUser});
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().reason == DenialReason::Privileged);
}

TEST_CASE("a ContractId keeps its name inline, up to a fixed size") {
    static_assert(sizeof(ContractId) <= ContractId::kMaxSize + 8, "stored inline, no heap pointer");
    static_assert(std::is_trivially_copyable_v<ContractId>);

    constexpr ContractId send{"mail.send"};
    static_assert(send.view() == "mail.send");
    CHECK(send == "mail.send");
    CHECK(send == ContractId{"mail.send"});
    CHECK(send != ContractId{"mail.sendx"});
    CHECK(ContractId{}.empty());
    CHECK(ContractId{"a.b"} < ContractId{"a.c"});

    const std::string longest(ContractId::kMaxSize, 'x');
    const auto fits = ContractId::parse(longest);
    REQUIRE(fits.has_value());
    CHECK(fits->size() == ContractId::kMaxSize);
}

TEST_CASE("a ContractId that does not fit is refused, never truncated") {
    // Truncating could make two operations share an id, so the Governor would check the wrong one.
    const std::string too_long(ContractId::kMaxSize + 1, 'x');
    const auto parsed = ContractId::parse(too_long);
    REQUIRE_FALSE(parsed.has_value());
    CHECK(parsed.error() == ContractIdError::TooLong);
    CHECK(ContractId::parse("").error() == ContractIdError::Empty);
    CHECK_THROWS_AS(ContractId{std::string_view{too_long}}, std::length_error);
}

TEST_CASE("the registry finds contracts by ContractId and by text") {
    auto reg = ContractRegistry::builtin();
    const ContractId id{"object.write"};
    CHECK(reg.find(id) == reg.find("object.write"));
    CHECK(reg.find(id) != nullptr);
}

TEST_CASE("tunable.set is a reversible local write that undoes itself") {
    const auto reg = ContractRegistry::builtin();
    const auto* set = reg.find("tunable.set");
    REQUIRE(set != nullptr);
    CHECK(set->effect == EffectClass::WriteLocal);
    CHECK(set->floor == Reversibility::Reversible);
    CHECK(set->required == Rights::Write);
    REQUIRE(set->inverse.has_value());
    CHECK(*set->inverse == ContractId{"tunable.set"});
}

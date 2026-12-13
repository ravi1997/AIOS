// Governor rules 1 to 6 from the design doc's interface specs (v0.2), one block per rule.

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"

using namespace aios::core;

namespace {

constexpr ObjectId kDoc{1};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

Effect effect(Operation op, const char* contract, Label arg = kTrusted, std::string payload = "p",
              Reversibility declared = Reversibility::Pure) {
    return Effect{op, kDoc, ContentRef::of(std::move(payload)), declared, arg, contract};
}

Proposal<StepSpec> propose(std::vector<Effect> effects, Label evidence = kTrusted) {
    return Proposal<StepSpec>{StepSpec{StepId{1}, "t", std::move(effects), Budget{}}, {}, {}, evidence, {}, JudgeId{1}};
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

struct Fixture {
    AuditLog log;
    ContractRegistry contracts = ContractRegistry::builtin();
    Policy policy;

    std::expected<Authorized<StepSpec>, Denial> run(const Proposal<StepSpec>& p, Rights r, Budget b = kPlenty,
                                                    std::optional<UserApproval> a = std::nullopt) {
        Governor gov{policy, contracts, test_table(), log};
        return gov.authorize(p, caps(r), b, a);
    }
};

}  // namespace

TEST_CASE("rule 1: the caller must hold a capability with the contract's required rights") {
    Fixture f;
    CHECK_FALSE(f.run(propose({effect(Operation::Write, "object.write")}), Rights::Read).has_value());
    CHECK(f.run(propose({effect(Operation::Write, "object.write")}), Rights::Write).has_value());
}

TEST_CASE("rule 2: effective reversibility is the stricter of floor and declared class") {
    Fixture f;
    f.policy.auto_approve_up_to = Reversibility::Reversible;
    // Declared stricter than the floor: the declaration wins.
    auto r = f.run(propose({effect(Operation::Write, "object.write", kTrusted, "p", Reversibility::Irreversible)}),
                   Rights::Write);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().reason == DenialReason::NeedsApproval);
}

TEST_CASE("rule 3: a sink argument more tainted than max_taint needs approval whatever is held") {
    Fixture f;
    f.policy.standing_grants.push_back(StandingGrant{"mail.send", {ContentRef::of("alice@example")}});
    // Trusted recipient covered by a standing grant: allowed.
    CHECK(f.run(propose({effect(Operation::Send, "mail.send", kTrusted, "alice@example")}), Rights::Send).has_value());
    // Same, but the argument is tainted: the grant does not waive taint.
    auto tainted = f.run(propose({effect(Operation::Send, "mail.send", kUntrusted, "alice@example")}), Rights::Send);
    REQUIRE_FALSE(tainted.has_value());
    CHECK(tainted.error().reason == DenialReason::NeedsApproval);
    // Tainted evidence taints the arguments too.
    CHECK_FALSE(
        f.run(propose({effect(Operation::Send, "mail.send", kTrusted, "alice@example")}, kUntrusted), Rights::Send)
            .has_value());
    // With the user's approval it goes through.
    CHECK(f.run(propose({effect(Operation::Send, "mail.send", kUntrusted, "alice@example")}), Rights::Send, kPlenty,
                UserApproval{StepId{1}, kUser})
              .has_value());
}

TEST_CASE("rule 3: non-sink arguments accept data up to their max_taint") {
    Fixture f;
    // object.write's content is not a sink and accepts untrusted data: writing a received
    // document into a local object needs no approval.
    CHECK(f.run(propose({effect(Operation::Write, "object.write", kUntrusted)}), Rights::Write).has_value());
}

TEST_CASE("rule 4: external and irreversible effects need approval unless a standing grant covers them") {
    Fixture f;
    const auto p = propose({effect(Operation::Send, "mail.send", kTrusted, "bob@example")});
    CHECK_FALSE(f.run(p, Rights::Send).has_value());

    f.policy.standing_grants.push_back(StandingGrant{"mail.send", {ContentRef::of("alice@example")}});
    CHECK_FALSE(f.run(p, Rights::Send).has_value());  // grant covers another recipient only

    f.policy.standing_grants.push_back(StandingGrant{"mail.send", {ContentRef::of("bob@example")}});
    CHECK(f.run(p, Rights::Send).has_value());

    // A grant for one contract never covers another.
    f.policy.standing_grants.push_back(StandingGrant{"mail.send", {ContentRef::of("x")}});
    CHECK_FALSE(f.run(propose({effect(Operation::Export, "data.export", kTrusted, "x")}), Rights::Export).has_value());
}

TEST_CASE("rule 5: privileged contracts are never authorised for a judge's proposal") {
    Fixture f;
    f.contracts.add(ServiceContract{"policy.set",
                                    SemVer{1, 0, 0},
                                    {},
                                    EffectClass::Privileged,
                                    Reversibility::Reversible,
                                    Rights::Write,
                                    Budget{},
                                    std::nullopt});
    f.policy.standing_grants.push_back(StandingGrant{"policy.set", {ContentRef::of("p")}});
    auto r = f.run(propose({effect(Operation::Write, "policy.set")}), Rights::Write, kPlenty,
                   UserApproval{StepId{1}, kUser});
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().reason == DenialReason::Privileged);
}

TEST_CASE("rule 6: the contracts' cost bounds must fit the remaining budget") {
    Fixture f;
    // object.write costs at most 1000 ns; two of them need 2000 ns.
    const auto p = propose({effect(Operation::Write, "object.write"), effect(Operation::Write, "object.write")});
    auto tight = f.run(p, Rights::Write, Budget{1'500, 0, 0});
    REQUIRE_FALSE(tight.has_value());
    CHECK(tight.error().reason == DenialReason::OverBudget);
    CHECK(f.run(p, Rights::Write, Budget{2'000, 0, 0}).has_value());
}

TEST_CASE("budget addition saturates instead of wrapping") {
    const Budget big{UINT64_MAX - 1, 0, 0};
    CHECK((big + Budget{10, 0, 0}).cpu_ns == UINT64_MAX);
}

TEST_CASE("rule 6: an overflowing budget total is refused, not saturated") {
    Fixture f;
    auto p = propose({effect(Operation::Write, "object.write")});
    p.value.budget = Budget{UINT64_MAX - 1, 0, 0};
    auto r = f.run(p, Rights::Write, Budget{UINT64_MAX, UINT64_MAX, UINT64_MAX});
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().reason == DenialReason::OverBudget);
}

TEST_CASE("rule 4: a permissive policy cannot waive approval for irreversible effects") {
    Fixture f;
    f.policy.auto_approve_up_to = Reversibility::Irreversible;
    auto r = f.run(propose({effect(Operation::Write, "object.write", kTrusted, "p", Reversibility::Irreversible)}),
                   Rights::Write);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().reason == DenialReason::NeedsApproval);
    // A standing grant for this exact call does cover it.
    f.policy.standing_grants.push_back(StandingGrant{"object.write", {ContentRef::of("p")}});
    CHECK(f.run(propose({effect(Operation::Write, "object.write", kTrusted, "p", Reversibility::Irreversible)}),
                Rights::Write)
              .has_value());
}

TEST_CASE("rule 1: only live capabilities count; forged and revoked ones are ignored") {
    AuditLog log;
    const auto contracts = ContractRegistry::builtin();
    CapTable table;
    Governor gov{Policy{}, contracts, table, log};
    const auto p = propose({effect(Operation::Write, "object.write")});

    CapSet forged;
    forged.add(Cap{CapId{1}, kDoc, Rights::Write, kUser});  // looks right, never minted
    auto r = gov.authorize(p, forged, kPlenty);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().reason == DenialReason::MissingCapability);

    const auto root = *table.mint_root(kUser, kDoc, Rights::Write | Rights::Delegate);
    const auto child = *table.derive(root, Rights::Write);
    CapSet held;
    held.add(child);
    CHECK(gov.authorize(p, held, kPlenty).has_value());

    table.revoke(root.id);  // revoking the parent revokes the child
    auto revoked = gov.authorize(p, held, kPlenty);
    REQUIRE_FALSE(revoked.has_value());
    CHECK(revoked.error().reason == DenialReason::MissingCapability);
}

TEST_CASE("rule 1: the primitive's own rights are required as well as the contract's") {
    Fixture f;
    // A Delete dressed up as object.write must not ride on a Write-only capability.
    auto del = f.run(propose({effect(Operation::Delete, "object.write")}), Rights::Write);
    REQUIRE_FALSE(del.has_value());
    CHECK(del.error().reason == DenialReason::MissingCapability);
    CHECK(f.run(propose({effect(Operation::Delete, "object.write")}), Rights::Write | Rights::Delete).has_value());

    // An Export dressed up as mail.send needs Export rights, even with the user's approval.
    const UserApproval yes{StepId{1}, kUser};
    auto exp = f.run(propose({effect(Operation::Export, "mail.send")}), Rights::Send, kPlenty, yes);
    REQUIRE_FALSE(exp.has_value());
    CHECK(exp.error().reason == DenialReason::MissingCapability);
}

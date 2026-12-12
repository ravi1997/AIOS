// The executor rechecks authority at commit time: revoking a capability after the Governor
// authorised a Step stops the Step from committing.

#include "aios/sim/executor.hpp"

#include <doctest/doctest.h>

using namespace aios;

TEST_CASE("an authorised Step does not commit once its capability is revoked") {
    constexpr core::PrincipalId kUser{1};
    constexpr core::ObjectId kDoc{5};
    sim::ObjectStore store;
    store.put(kDoc, "before");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};

    const auto root = *table.mint_root(kUser, kDoc, core::Rights::Write | core::Rights::Delegate);
    const auto child = *table.derive(root, core::Rights::Write);
    core::CapSet held;
    held.add(child);

    const core::Effect write{core::Operation::Write,          kDoc,           "after",
                             core::Reversibility::Reversible, core::kTrusted, "object.write"};
    const core::Proposal<core::StepSpec> p{
        core::StepSpec{core::StepId{1}, "w", {write}, core::Budget{}}, {}, {}, core::kTrusted, {}, core::JudgeId{1}};
    auto authorized = gov.authorize(p, held, core::Budget{1'000'000, 0, 0});
    REQUIRE(authorized.has_value());
    const auto records_before = log.entries().size();

    table.revoke(root.id);
    auto ran = executor.run(*authorized);
    REQUIRE_FALSE(ran.has_value());
    CHECK(ran.error() == sim::ExecError::Revoked);
    CHECK(store.get(kDoc) == "before");
    CHECK(executor.effects_committed() == 0);

    // The abort is a Governor decision, so it is audited.
    REQUIRE(log.entries().size() > records_before);
    CHECK(log.entries().back().verdict == core::Verdict::Aborted);
    CHECK(log.entries().back().reason == core::DenialReason::MissingCapability);
}

#pragma once

#include <algorithm>
#include <vector>

#include <doctest/doctest.h>

#include "aios/core/audit.hpp"
#include "aios/core/cap_table.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/judge.hpp"
#include "aios/services/context.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/memory.hpp"
#include "fixtures.hpp"

namespace aios::test {

/// A view of exactly `claims`, made the only way sim::run_goal accepts: the Claims are recorded
/// into their owner's Memory space under an authorized Step and come back through
/// context.assemble. Uses its own Governor and audit log, so the caller's audit is untouched.
inline core::ContextView assembled(const std::vector<core::Claim>& claims) {
    constexpr core::ObjectId kSpace{0xC0'47E7};
    constexpr core::Budget kPlenty{1'000'000, 1'000'000, 1'000'000};
    const core::PrincipalId owner = claims.empty() ? core::PrincipalId{1} : claims.front().owner;

    core::ContractRegistry contracts = core::ContractRegistry::builtin();
    REQUIRE(services::KnowledgeService::register_contracts(contracts));
    REQUIRE(services::MemoryService::register_contracts(contracts));
    REQUIRE(services::ContextService::register_contracts(contracts));
    core::CapTable table;
    core::AuditLog audit;
    core::Governor gov{core::Policy{}, contracts, table, audit};
    services::KnowledgeService knowledge{gov, table};
    services::MemoryService memory{audit, gov, table, kMemorySecret};
    services::ContextService context{knowledge, memory};
    REQUIRE(memory.open_space(kSpace, owner));

    core::CapSet caps;
    caps.add(*table.mint_root(owner, kSpace, core::Rights::Read | core::Rights::Create));
    services::ContextQuery query;
    query.memory_spaces = {kSpace};
    query.budget = kPlenty;
    for (const core::Claim& c : claims) {
        const core::StepSpec spec{core::StepId{c.id.v},
                                  "record",
                                  {core::Effect{core::Operation::Create, kSpace,
                                                core::ContentRef::of(services::MemoryService::payload_for(c.id)),
                                                core::Reversibility::Reversible, c.label, "memory.record"}},
                                  core::Budget{1, 0, 0}};
        auto auth = gov.authorize(core::Proposal<core::StepSpec>{spec, {}, {}, c.label, {}, core::JudgeId{1}}, caps,
                                  kPlenty, core::UserApproval{core::StepId{c.id.v}, owner});
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "test").has_value());
        query.now = std::max(query.now, c.recorded_at);
        query.only.push_back(c.id);
    }
    if (claims.empty()) {
        query.only.push_back(core::ClaimId{0});  // nothing has id 0: an empty, assembled view
    }
    auto id = context.assemble(caps, core::GoalId{1}, core::StepId{1}, query);
    REQUIRE(id.has_value());
    return *context.view(*id);  // a copy keeps the stamp
}

}  // namespace aios::test

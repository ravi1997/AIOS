// M8.1b: an agent runs its Goal through the Governor holding only its own capabilities, and is
// destroyed when the Goal completes.

#include <array>
#include <ranges>
#include <vector>

#include <doctest/doctest.h>

#include "../support/assembled.hpp"
#include "aios/core/audit.hpp"
#include "aios/core/cap_table.hpp"
#include "aios/core/goal.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/service_contract.hpp"
#include "aios/planning/ask_user.hpp"
#include "aios/planning/rule_planner.hpp"
#include "aios/sim/agent_runner.hpp"
#include "aios/sim/executor.hpp"
#include "aios/sim/object_store.hpp"

using namespace aios;
using core::ObjectId;
using core::Rights;

namespace {
constexpr core::PrincipalId kUser{1};
constexpr core::Budget kBudget{1'000'000, 0, 0};

struct World {
    sim::ObjectStore store;
    sim::Outbox outbox;
    core::AuditLog log;
    core::ContractRegistry contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor governor{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, governor};
    core::CapSet user_caps;
    planning::RuleTable rules;
    sim::Principals principals;
    sim::AgentManager agents{table, principals};

    World() {
        for (std::uint64_t i = 1; i <= 2; ++i) {
            store.put(ObjectId{i}, "doc");
            if (auto cap = table.mint_root(kUser, ObjectId{i}, Rights::Read | Rights::Write | Rights::Delegate)) {
                user_caps.add(*cap);
            }
        }
        rules.add({"archive",
                   {{core::Operation::Read, "object.read", {}},
                    {core::Operation::Write, "object.write", store.content().put("[archived]")}}});
    }

    static core::ContextView intent(std::uint64_t object) {
        core::Claim c{};
        c.id = core::ClaimId{1};
        c.subject = ObjectId{object};
        c.predicate = "intent";
        c.object = "archive";
        c.status = core::EpistemicStatus::UserAsserted;
        c.owner = kUser;
        return test::assembled({c});
    }
};
}  // namespace

TEST_CASE("an agent completes its Goal with its own attenuated capabilities and is then retired") {
    World w;
    const std::array grants{sim::Grant{ObjectId{1}, Rights::Read | Rights::Write}};
    const auto agent = w.agents.spawn(core::GoalId{1}, kUser, w.user_caps, grants);
    REQUIRE(agent.has_value());
    const core::CapSet held = w.agents.find(*agent)->caps;

    core::Goal goal{core::GoalId{1}, kUser};
    planning::RulePlanner planner{core::JudgeId{1}, goal.id(), w.rules};
    planning::AskUserJudge asker{core::JudgeId{2}};
    const auto result =
        sim::run_as_agent(w.agents, *agent, goal, planner, asker, World::intent(1), w.governor, w.executor, kBudget);
    REQUIRE(result.has_value());
    CHECK(result->outcome == sim::Outcome::Completed);
    CHECK(w.store.get(ObjectId{1}) == "[archived]");
    REQUIRE_FALSE(w.log.entries().empty());
    for (const auto& r : w.log.entries()) {
        CHECK(r.actor == *agent);  // the audit names the agent domain, not the user
    }
    CHECK(w.agents.find(*agent) == nullptr);  // destroyed after its Goal
    for (const auto& cap : held.caps()) {
        CHECK_FALSE(w.table.live(cap));
    }
}

TEST_CASE("an agent cannot touch an object outside its grant, even one its user owns") {
    World w;
    const std::array grants{sim::Grant{ObjectId{1}, Rights::Read | Rights::Write}};
    const auto agent = w.agents.spawn(core::GoalId{1}, kUser, w.user_caps, grants);
    REQUIRE(agent.has_value());
    core::Goal goal{core::GoalId{1}, kUser};
    planning::RulePlanner planner{core::JudgeId{1}, goal.id(), w.rules};
    planning::AskUserJudge asker{core::JudgeId{2}};
    const auto result =
        sim::run_as_agent(w.agents, *agent, goal, planner, asker, World::intent(2), w.governor, w.executor, kBudget);
    REQUIRE(result.has_value());
    CHECK(result->outcome == sim::Outcome::AskedUser);
    CHECK(w.store.get(ObjectId{2}) == "doc");
    CHECK(w.agents.find(*agent) != nullptr);  // still alive: the Goal is not done
    CHECK_FALSE(w.log.entries().empty());     // the denial was audited
}

TEST_CASE("an agent runs only its own Goal") {
    World w;
    const std::array grants{sim::Grant{ObjectId{1}, Rights::Read | Rights::Write}};
    const auto agent = w.agents.spawn(core::GoalId{1}, kUser, w.user_caps, grants);
    REQUIRE(agent.has_value());
    core::Goal other{core::GoalId{2}, kUser};
    planning::RulePlanner planner{core::JudgeId{1}, other.id(), w.rules};
    planning::AskUserJudge asker{core::JudgeId{2}};
    CHECK(sim::run_as_agent(w.agents, *agent, other, planner, asker, World::intent(1), w.governor, w.executor, kBudget)
              .error() == sim::AgentRunError::WrongGoal);
    core::Goal same_id_other_user{core::GoalId{1}, core::PrincipalId{2}};
    CHECK(sim::run_as_agent(w.agents, *agent, same_id_other_user, planner, asker, World::intent(1), w.governor,
                            w.executor, kBudget)
              .error() == sim::AgentRunError::WrongGoal);
    CHECK(w.agents.find(*agent) != nullptr);
    CHECK(sim::run_as_agent(w.agents, core::PrincipalId{999}, other, planner, asker, World::intent(1), w.governor,
                            w.executor, kBudget)
              .error() == sim::AgentRunError::NoSuchAgent);
    CHECK(w.store.get(ObjectId{1}) == "doc");
}

TEST_CASE("M8.1d: a delegated set mixing the user's and an agent's capabilities is refused and audited") {
    World w;
    const std::array grants{sim::Grant{ObjectId{1}, Rights::Read | Rights::Write}};
    const auto agent = w.agents.spawn(core::GoalId{1}, kUser, w.user_caps, grants);
    REQUIRE(agent.has_value());
    core::CapSet mixed = w.agents.find(*agent)->caps;
    REQUIRE(mixed.add(w.user_caps.caps()[1]));  // the user's own capability for object 2

    core::Goal goal{core::GoalId{1}, kUser};
    planning::RulePlanner planner{core::JudgeId{1}, goal.id(), w.rules};
    planning::AskUserJudge asker{core::JudgeId{2}};
    const auto result = sim::run_goal(goal, planner, asker, World::intent(1), w.governor, w.executor, mixed, kBudget);
    CHECK(result.outcome == sim::Outcome::AskedUser);
    CHECK(w.store.get(ObjectId{1}) == "doc");
    REQUIRE_FALSE(w.log.entries().empty());
    CHECK(w.log.entries().back().reason == core::DenialReason::MixedHolders);
}

TEST_CASE("an agent with no grants is still audited as itself") {
    World w;
    const auto agent = w.agents.spawn(core::GoalId{1}, kUser, w.user_caps, {});
    REQUIRE(agent.has_value());
    CHECK(w.agents.find(*agent)->caps.domain() == *agent);
    core::Goal goal{core::GoalId{1}, kUser};
    planning::RulePlanner planner{core::JudgeId{1}, goal.id(), w.rules};
    planning::AskUserJudge asker{core::JudgeId{2}};
    const auto result =
        sim::run_as_agent(w.agents, *agent, goal, planner, asker, World::intent(1), w.governor, w.executor, kBudget);
    REQUIRE(result.has_value());
    CHECK(result->outcome == sim::Outcome::AskedUser);
    REQUIRE_FALSE(w.log.entries().empty());
    for (const auto& r : w.log.entries()) {
        CHECK(r.actor == *agent);  // not the boot root
    }
}

TEST_CASE("a counterfeit holder is never written into the audit") {
    World w;
    const std::array grants{sim::Grant{ObjectId{1}, Rights::Read | Rights::Write}};
    const auto agent = w.agents.spawn(core::GoalId{1}, kUser, w.user_caps, grants);
    REQUIRE(agent.has_value());
    core::Cap forged = w.agents.find(*agent)->caps.caps().front();
    forged.holder = kUser;  // claims to be the user
    core::CapSet presented{*agent};
    presented.add(forged);
    core::Goal goal{core::GoalId{1}, kUser};
    planning::RulePlanner planner{core::JudgeId{1}, goal.id(), w.rules};
    planning::AskUserJudge asker{core::JudgeId{2}};
    const auto result =
        sim::run_goal(goal, planner, asker, World::intent(1), w.governor, w.executor, presented, kBudget);
    CHECK(result.outcome == sim::Outcome::AskedUser);
    CHECK(w.store.get(ObjectId{1}) == "doc");
    REQUIRE_FALSE(w.log.entries().empty());
    for (const auto& r : w.log.entries()) {
        CHECK(r.actor == *agent);  // the declared domain, never the forged holder
        CHECK(r.actor != kUser);
    }
}

TEST_CASE("run_goal refuses a view that did not come from context.assemble") {
    World w;
    core::Goal goal{core::GoalId{1}, kUser};
    planning::RulePlanner planner{core::JudgeId{1}, goal.id(), w.rules};
    planning::AskUserJudge asker{core::JudgeId{2}};
    const core::ContextView forged(World::intent(1).claims() | std::ranges::to<std::vector>(), {});
    REQUIRE_FALSE(forged.assembled());
    const auto result = sim::run_goal(goal, planner, asker, forged, w.governor, w.executor, w.user_caps, kBudget);
    CHECK(result.outcome == sim::Outcome::AskedUser);
    CHECK(result.steps_committed == 0);
    CHECK(goal.state() == core::GoalState::Received);  // never planned
    CHECK(w.store.get(ObjectId{1}) == "doc");
    CHECK(w.log.entries().empty());  // the Governor was never asked
}

#pragma once

#include <cstdint>
#include <expected>
#include <optional>

#include "aios/sim/agent.hpp"
#include "aios/sim/goal_runner.hpp"

namespace aios::sim {

enum class AgentRunError : std::uint8_t {
    NoSuchAgent,
    WrongGoal,  ///< An agent exists for one Goal, of one user, only.
};

/// Runs `goal` inside `agent`'s protection domain (roadmap M8.1b): the Governor sees only the
/// agent's attenuated capabilities, never the user's. When the Goal completes, the agent is
/// retired and all its capabilities are revoked; if it stops to ask the user, it stays alive so
/// the Goal can resume.
/// TODO(roadmap M8.1c): audit records name the agent domain as actor; today the actor is the
/// principal at the root of the delegation (the user).
template <class Planner, class Asker>
std::expected<RunResult, AgentRunError> run_as_agent(AgentManager& agents, core::PrincipalId agent, core::Goal& goal,
                                                     Planner& planner, Asker& asker, const core::ContextView& view,
                                                     core::Governor& governor, Executor& executor, core::Budget budget,
                                                     std::optional<core::PrincipalId> approved_by = std::nullopt) {
    const Agent* a = agents.find(agent);
    if (a == nullptr) {
        return std::unexpected(AgentRunError::NoSuchAgent);
    }
    if (a->goal != goal.id() || a->user != goal.owner()) {
        return std::unexpected(AgentRunError::WrongGoal);
    }
    const core::CapSet caps = a->caps;  // the agent's own authority, and nothing else
    RunResult result = run_goal(goal, planner, asker, view, governor, executor, caps, budget, approved_by);
    if (result.outcome == Outcome::Completed) {
        (void)agents.retire(agent);
    }
    return result;
}

}  // namespace aios::sim

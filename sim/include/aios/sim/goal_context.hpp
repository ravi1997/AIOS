#pragma once

#include <cstddef>
#include <optional>

#include "aios/core/goal.hpp"
#include "aios/services/context.hpp"
#include "aios/sim/goal_runner.hpp"

namespace aios::sim {

/// Releases every context view `goal` assembled once it has ended (Completed, Cancelled or
/// Failed), so no working set outlives its Goal (roadmap M2.34). Returns how many were released;
/// 0 while the goal is still live, since a goal waiting on the user resumes from its views.
inline std::size_t release_if_ended(services::ContextService& context, const core::Goal& goal) {
    return core::is_terminal(goal.state()) ? context.end_goal(goal.id()) : 0;
}

/// run_goal over a view held by `context`, then `release_if_ended`. A view that no longer exists
/// (released, or its Step ended) is never judged: the user is asked instead.
template <class Planner, class Asker>
RunResult run_goal_in_context(core::Goal& goal, Planner& planner, Asker& asker, services::ContextService& context,
                              core::ViewId view, core::Governor& governor, Executor& executor, const core::CapSet& caps,
                              core::Budget budget, std::optional<core::PrincipalId> approved_by = std::nullopt) {
    const core::ContextView* live = context.view(view);
    if (live == nullptr) {
        return detail::ask("This goal's context is no longer available; nothing was done.", 0);
    }
    // run_goal reads the view throughout, and nothing it calls releases views, so `live` stays valid.
    RunResult result = run_goal(goal, planner, asker, *live, governor, executor, caps, budget, approved_by);
    (void)release_if_ended(context, goal);
    return result;
}

}  // namespace aios::sim

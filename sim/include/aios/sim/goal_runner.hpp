#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include "aios/core/goal.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/judge.hpp"
#include "aios/planning/ask_user.hpp"
#include "aios/sim/executor.hpp"

namespace aios::sim {

enum class Outcome : std::uint8_t { Completed, AskedUser };

struct RunResult {
    Outcome outcome{Outcome::AskedUser};
    std::optional<planning::Question> question;  ///< Set when the user is asked.
    std::size_t steps_committed{0};
};

namespace detail {
inline RunResult ask(std::string text, std::size_t committed) {
    return RunResult{Outcome::AskedUser, planning::Question{std::move(text), {}}, committed};
}
}  // namespace detail

/// Drives one Goal from intent to completion through the Governor, or stops and asks the user.
///
/// Received -> plan (or ask) -> whole-plan authorisation (or ask for approval) -> each Step
/// authorised again and executed in plan order -> Verifying -> Completed. Any denial or failed
/// Step ends in a question for the user, never in a silent failure, and nothing runs without an
/// Authorized token. This is the loop experiment E2 checks with L0 judges only.
/// TODO(roadmap M8): agents run this loop inside their own protection domain.
template <class Planner, class Asker>
RunResult run_goal(core::Goal& goal, Planner& planner, Asker& asker, const core::ContextView& view,
                   core::Governor& governor, Executor& executor, const core::CapSet& caps, core::Budget budget) {
    auto proposed = planning::plan_or_ask(planner, asker, view, budget);
    if (auto* q = std::get_if<core::Proposal<planning::Question>>(&proposed)) {
        return RunResult{Outcome::AskedUser, std::move(q->value), 0};
    }
    auto& plan = std::get<core::Proposal<core::Plan>>(proposed);
    if (!goal.apply(core::GoalEvent::Plan)) {
        return detail::ask("This goal cannot be planned in its current state.", 0);
    }

    auto authorized = governor.authorize(plan, caps, budget);
    if (!authorized) {
        if (authorized.error().reason == core::DenialReason::NeedsApproval) {
            (void)goal.apply(core::GoalEvent::RequestApproval);
            return detail::ask("This plan needs your approval: " + authorized.error().detail, 0);
        }
        return detail::ask("I cannot carry out this plan: " + authorized.error().detail, 0);
    }
    if (!goal.authorize(*authorized) || !goal.apply(core::GoalEvent::Start)) {
        return detail::ask("The plan was authorised but the goal could not start.", 0);
    }

    std::size_t committed = 0;
    for (const std::size_t i : core::remaining_steps(plan.value, goal)) {
        const core::StepSpec& spec = plan.value.steps[i];
        const core::Proposal<core::StepSpec> step{spec, plan.confidence, plan.justification, plan.label,
                                                  {},   plan.judge};
        auto token = governor.authorize(step, caps, budget);
        if (!token) {
            (void)goal.apply(core::GoalEvent::Replan);
            return detail::ask("Step '" + spec.name + "' was refused: " + token.error().detail, committed);
        }
        if (!executor.run(*token)) {
            (void)goal.apply(core::GoalEvent::Replan);
            return detail::ask("Step '" + spec.name + "' failed and was rolled back.", committed);
        }
        (void)goal.record_commit(spec.id);
        ++committed;
    }
    // TODO(roadmap M4.6+): L0 verification is "every Step committed"; real checks come later.
    (void)goal.apply(core::GoalEvent::Finish);
    (void)goal.apply(core::GoalEvent::Verify);
    return RunResult{Outcome::Completed, std::nullopt, committed};
}

}  // namespace aios::sim

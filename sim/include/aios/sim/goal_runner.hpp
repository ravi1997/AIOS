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
    return RunResult{Outcome::AskedUser, planning::Question{std::move(text), {}, std::nullopt}, committed};
}
}  // namespace detail

/// Drives one Goal from intent to completion through the Governor, or stops and asks the user.
///
/// Received -> plan (or ask) -> whole-plan authorisation (or ask for approval) -> each Step
/// authorised again and executed in plan order -> Verifying -> Completed. Any denial or failed
/// Step ends in a question for the user, never in a silent failure, and nothing runs without an
/// Authorized token. `view` must come from context.assemble (see core::ContextView::assembled).
/// This is the loop experiment E2 checks with L0 judges only.
/// TODO(roadmap M8): agents run this loop inside their own protection domain.
/// `approved_by` is set only when the user explicitly approved this Goal (for example with the
/// shell's `approve`); it then approves the whole plan and each of its Steps, nothing else.
template <class Planner, class Asker>
RunResult run_goal(core::Goal& goal, Planner& planner, Asker& asker, const core::ContextView& view,
                   core::Governor& governor, Executor& executor, const core::CapSet& caps, core::Budget budget,
                   std::optional<core::PrincipalId> approved_by = std::nullopt) {
    // Only context.assemble may feed a Judge whose output is acted on (M2.5c): a hand-built view
    // could carry Claims the caller cannot read, or hide a tainted one.
    if (!view.assembled()) {
        return detail::ask("This goal's context did not come from context.assemble; nothing was done.", 0);
    }
    auto proposed = planning::plan_or_ask(planner, asker, view, budget);
    if (auto* q = std::get_if<core::Proposal<planning::Question>>(&proposed)) {
        return RunResult{Outcome::AskedUser, std::move(q->value), 0};
    }
    auto& plan = std::get<core::Proposal<core::Plan>>(proposed);
    // A goal that was planned before (and denied, or left waiting for approval) goes straight
    // back to the Governor, so a user's fix (a new capability, an approval) lets it recover.
    const bool awaiting = goal.state() == core::GoalState::AwaitingApproval;
    const bool planned = awaiting || goal.state() == core::GoalState::Planned;
    if (!planned && !goal.apply(core::GoalEvent::Plan)) {
        return detail::ask("This goal cannot be planned in its current state.", 0);
    }

    std::optional<core::UserApproval> plan_approval;
    if (approved_by) {
        plan_approval = core::UserApproval{core::StepId{}, *approved_by, goal.id()};
    }
    auto authorized = governor.authorize(plan, caps, budget, plan_approval);
    if (!authorized) {
        if (authorized.error().reason == core::DenialReason::NeedsApproval) {
            if (!awaiting) {
                (void)goal.apply(core::GoalEvent::RequestApproval);
            }
            return detail::ask("This plan needs your approval (" + authorized.error().detail + ").", 0);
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
        std::optional<core::UserApproval> step_approval;
        if (approved_by) {
            step_approval = core::UserApproval{spec.id, *approved_by};
        }
        auto token = governor.authorize(step, caps, budget, step_approval);
        if (!token) {
            (void)goal.apply(core::GoalEvent::Replan);
            return detail::ask("Step '" + spec.name + "' was refused: " + token.error().detail, committed);
        }
        if (!executor.run(*token)) {
            (void)goal.apply(core::GoalEvent::Replan);
            return detail::ask("Step '" + spec.name + "' failed and was rolled back.", committed);
        }
        (void)goal.record_commit(spec.id);
        for (std::size_t e = 0; e < spec.effects.size(); ++e) {
            const auto op = spec.effects[e].op;
            if (op == core::Operation::Send || op == core::Operation::Export) {
                (void)goal.record_external_sent(spec.id, e);  // until the far side acknowledges it
            }
        }
        ++committed;
    }
    // TODO(roadmap M4.6+): L0 verification is "every Step committed"; real checks come later.
    (void)goal.apply(core::GoalEvent::Finish);
    (void)goal.apply(core::GoalEvent::Verify);
    return RunResult{Outcome::Completed, std::nullopt, committed};
}

}  // namespace aios::sim

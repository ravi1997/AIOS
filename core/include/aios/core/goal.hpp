#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "aios/core/governor.hpp"
#include "aios/core/id.hpp"

namespace aios::core {

/// The Goal lifecycle (design doc, interface specs v0.2): eight states plus three side states.
/// Understood merges into Received and Validated into Authorized.
enum class GoalState : std::uint8_t {
    Received,
    Planned,
    AwaitingApproval,
    Authorized,
    Executing,
    Verifying,
    Completed,
    Replanning,
    Paused,
    Cancelled,
    Failed,
};

enum class GoalEvent : std::uint8_t {
    Plan,             ///< Received or Replanning -> Planned
    RequestApproval,  ///< Planned -> AwaitingApproval (the Governor said approval is needed)
    Authorize,        ///< Planned or AwaitingApproval -> Authorized; only via Goal::authorize
    Start,            ///< Authorized -> Executing
    Finish,           ///< Executing -> Verifying
    Verify,           ///< Verifying -> Completed
    Replan,           ///< Executing or Verifying -> Replanning (a step or check failed)
    Pause,            ///< any active state -> Paused (by the user)
    Resume,           ///< Paused -> where it left off; only via Goal, which knows where that is
    Cancel,           ///< any non-terminal state -> Cancelled (by the user)
    Fail,             ///< any non-terminal state -> Failed
};

[[nodiscard]] constexpr bool is_terminal(GoalState s) noexcept {
    return s == GoalState::Completed || s == GoalState::Cancelled || s == GoalState::Failed;
}

/// The pure transition function. Nullopt means the event is not allowed in that state.
/// Resume always yields nullopt here because the target depends on history; see Goal.
[[nodiscard]] constexpr std::optional<GoalState> next(GoalState from, GoalEvent e) noexcept {
    using S = GoalState;
    using E = GoalEvent;
    if (is_terminal(from)) {
        return std::nullopt;
    }
    switch (e) {
        case E::Cancel: return S::Cancelled;
        case E::Fail: return S::Failed;
        case E::Pause: return from == S::Paused ? std::nullopt : std::optional{S::Paused};
        case E::Resume: return std::nullopt;
        case E::Plan: return from == S::Received || from == S::Replanning ? std::optional{S::Planned} : std::nullopt;
        case E::RequestApproval: return from == S::Planned ? std::optional{S::AwaitingApproval} : std::nullopt;
        case E::Authorize:
            return from == S::Planned || from == S::AwaitingApproval ? std::optional{S::Authorized} : std::nullopt;
        case E::Start: return from == S::Authorized ? std::optional{S::Executing} : std::nullopt;
        case E::Finish: return from == S::Executing ? std::optional{S::Verifying} : std::nullopt;
        case E::Verify: return from == S::Verifying ? std::optional{S::Completed} : std::nullopt;
        case E::Replan:
            return from == S::Executing || from == S::Verifying ? std::optional{S::Replanning} : std::nullopt;
    }
    return std::nullopt;
}

/// Where a Goal paused in `interrupted` resumes. An interrupted Executing Goal resumes in
/// Authorized, so execution restarts through the Governor's checks rather than mid-flight.
[[nodiscard]] constexpr GoalState resume_state(GoalState interrupted) noexcept {
    return interrupted == GoalState::Executing ? GoalState::Authorized : interrupted;
}

/// One outbound effect: effect `effect` of Step `step`.
struct OutboundRef {
    StepId step;
    std::size_t effect{0};

    bool operator==(const OutboundRef&) const = default;
};

/// One Goal's lifecycle. The only way into Authorized is a token the Governor minted, so no
/// event, Judge or agent can authorise a Goal by itself.
/// TODO(roadmap M4.1): every state change also becomes a Claim in the owner's Memory.
class Goal {
public:
    Goal(GoalId id, PrincipalId owner) noexcept : id_(id), owner_(owner) {}

    [[nodiscard]] GoalId id() const noexcept { return id_; }
    [[nodiscard]] PrincipalId owner() const noexcept { return owner_; }
    [[nodiscard]] GoalState state() const noexcept { return state_; }
    /// The audit record of the authorisation the Goal currently runs under, if any.
    [[nodiscard]] std::optional<AuditId> authorization() const noexcept { return authorization_; }

    /// Applies an event. Returns false, changing nothing, when the event is not allowed.
    /// Authorize is never accepted here; use authorize().
    bool apply(GoalEvent e) noexcept {
        if (e == GoalEvent::Authorize) {
            return false;
        }
        if (e == GoalEvent::Resume) {
            if (state_ != GoalState::Paused || !paused_from_) {
                return false;
            }
            state_ = resume_state(*paused_from_);
            if (*paused_from_ == GoalState::Executing && !unacknowledged_.empty()) {
                // An External effect may or may not have happened. It is never retried
                // automatically: the user sees the uncertainty and a fresh authorisation follows.
                state_ = GoalState::AwaitingApproval;
                authorization_.reset();
            }
            paused_from_.reset();
            return true;
        }
        const auto to = next(state_, e);
        if (!to) {
            return false;
        }
        if (*to == GoalState::Paused) {
            paused_from_ = state_;
        }
        if (*to == GoalState::Replanning || is_terminal(*to)) {
            authorization_.reset();  // approval of an old plan never carries over
            committed_.clear();      // the checkpoint belongs to the old plan
            checkpoint_plan_.reset();
        }
        state_ = *to;
        return true;
    }

    /// Moves Planned or AwaitingApproval to Authorized, bound to the Governor's decision on
    /// this Goal's own Plan. Each authorisation must be a fresh, audited decision: a token whose
    /// audit record is not newer than the last one this Goal accepted (for example one kept from
    /// before a replan) is refused, and so is an unaudited token (AuditId 0, from an exhausted
    /// log) or another Goal's Plan. Step tokens do not fit: a Goal runs only on a whole Plan.
    bool authorize(const Authorized<Plan>& token) noexcept {
        const auto to = next(state_, GoalEvent::Authorize);
        const AuditId audit = token.audit();
        if (!to || audit.v == 0 || (last_accepted_ && audit <= *last_accepted_) || token.value().goal != id_) {
            return false;
        }
        if (!unacknowledged_.empty()) {
            return false;  // outstanding External effects must be resolved first, whatever the policy
        }
        const Digest plan = plan_digest(token.value());
        if (checkpoint_plan_ != plan) {
            committed_.clear();  // a checkpoint is only valid for the plan it was made under
            checkpoint_plan_ = plan;
        }
        state_ = *to;
        authorization_ = audit;
        last_accepted_ = audit;
        return true;
    }

    /// Checkpoints a Step whose transaction committed. Only while Executing.
    bool record_commit(StepId step) {
        if (state_ != GoalState::Executing || committed(step)) {
            return false;
        }
        committed_.push_back(step);
        return true;
    }
    [[nodiscard]] bool committed(StepId step) const noexcept {
        return std::ranges::find(committed_, step) != committed_.end();
    }

    /// Notes that effect `effect` (index in its Step) left the machine and is not yet
    /// acknowledged. Outbound effects leave only after the Step's local commit, so the Step must
    /// already be checkpointed; that is what keeps it from ever being sent again on resume.
    bool record_external_sent(StepId step, std::size_t effect) {
        const OutboundRef ref{step, effect};
        if (state_ != GoalState::Executing || !committed(step) ||
            std::ranges::find(unacknowledged_, ref) != unacknowledged_.end()) {
            return false;
        }
        unacknowledged_.push_back(ref);
        return true;
    }
    /// The far side, or the user, resolved one outstanding External effect.
    bool acknowledge(StepId step, std::size_t effect) {
        const auto it = std::ranges::find(unacknowledged_, OutboundRef{step, effect});
        if (it == unacknowledged_.end()) {
            return false;
        }
        unacknowledged_.erase(it);
        return true;
    }
    /// Outstanding External effects. While any remain the Goal cannot be authorised again.
    [[nodiscard]] const std::vector<OutboundRef>& unacknowledged() const noexcept { return unacknowledged_; }

private:
    GoalId id_;
    PrincipalId owner_;
    GoalState state_{GoalState::Received};
    std::optional<GoalState> paused_from_;
    std::optional<AuditId> authorization_;
    std::optional<AuditId> last_accepted_;     ///< Survives replanning, so old tokens stay spent.
    std::vector<StepId> committed_;            ///< Checkpoint: Steps of the current plan that committed.
    std::optional<Digest> checkpoint_plan_;    ///< The plan `committed_` belongs to.
    std::vector<OutboundRef> unacknowledged_;  ///< External effects sent but not confirmed.
};

/// The Plan's Steps still to run, in execution order, skipping those the Goal checkpointed.
/// Empty when the Plan is malformed.
[[nodiscard]] inline std::vector<std::size_t> remaining_steps(const Plan& plan, const Goal& goal) {
    std::vector<std::size_t> out;
    if (const auto order = topological_order(plan)) {
        for (const std::size_t i : *order) {
            if (!goal.committed(plan.steps[i].id)) {
                out.push_back(i);
            }
        }
    }
    return out;
}

}  // namespace aios::core

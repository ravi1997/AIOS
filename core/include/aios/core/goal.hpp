#pragma once

#include <cstdint>
#include <optional>
#include <type_traits>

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
        }
        state_ = *to;
        return true;
    }

    /// Moves Planned or AwaitingApproval to Authorized, bound to the Governor's decision.
    /// Each authorisation must be a fresh, audited decision: a token whose audit record is not
    /// newer than the last one this Goal accepted (for example one kept from before a replan)
    /// is refused, and so is an unaudited token (AuditId 0, from an exhausted log).
    template <class T>
    bool authorize(const Authorized<T>& token) noexcept {
        const auto to = next(state_, GoalEvent::Authorize);
        const AuditId audit = token.audit();
        if (!to || audit.v == 0 || (last_accepted_ && audit <= *last_accepted_)) {
            return false;
        }
        if constexpr (std::is_same_v<T, Plan>) {
            if (token.value().goal != id_) {
                return false;  // another Goal's plan
            }
        }
        state_ = *to;
        authorization_ = audit;
        last_accepted_ = audit;
        return true;
    }

private:
    GoalId id_;
    PrincipalId owner_;
    GoalState state_{GoalState::Received};
    std::optional<GoalState> paused_from_;
    std::optional<AuditId> authorization_;
    std::optional<AuditId> last_accepted_;  ///< Survives replanning, so old tokens stay spent.
};

}  // namespace aios::core

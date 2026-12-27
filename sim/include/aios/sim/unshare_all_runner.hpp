#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <vector>

#include "aios/core/capability.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/plan_runner.hpp"

namespace aios::sim {

/// Runs `MemoryService::unshare_all_plan` (roadmap M2.72b): drops every grant of one space to
/// one principal, a Step at a time through PlanRunner, so the Governor audits each Step and each
/// record's memory.unshare. It stops at the first record Memory refuses; grants it already
/// dropped stay dropped. It acts with the capabilities it is given.
class UnshareAllRunner {
public:
    enum class RunError : std::uint8_t {
        NothingToRun,   ///< No plan, or it is finished or stopped.
        WrongApproval,  ///< The approval is not for exactly the next Step (or a re-entrant call).
        Denied,         ///< The Governor refused the Step; see `denial()`. It can be tried again.
        Refused,        ///< Memory refused a record; see `refusal()`. The run stops.
    };

    UnshareAllRunner(core::Governor& governor, const core::ContractRegistry& contracts, services::MemoryService& memory,
                     const core::CapSet& caps);

    /// Plans dropping every grant of `space` to `with` for `goal`, Step ids from `first`;
    /// replaces any earlier plan. Refusals are unshare_all_plan's, then the Governor's preflight of
    /// the whole Plan (MissingCapability, AuditUnavailable, PlanTooLarge; see `denial()`), before any
    /// Step runs.
    std::expected<void, services::MemoryError> start(core::ObjectId space, core::PrincipalId with, core::GoalId goal,
                                                     core::StepId first);

    /// The Step to run next, while the plan runs.
    [[nodiscard]] std::optional<core::StepId> next_step() const { return steps_.next_step(); }

    /// Runs the next Step, with the user's approval for it if the Governor needs one.
    std::expected<void, RunError> run_next(const std::optional<core::UserApproval>& approval = std::nullopt);

    [[nodiscard]] bool done() const { return steps_.done(); }
    [[nodiscard]] const std::optional<core::Denial>& denial() const { return steps_.denial(); }
    [[nodiscard]] const std::optional<services::MemoryError>& refusal() const { return refusal_; }
    /// The records whose grant this runner has not dropped (yet, or ever if it stopped), in run
    /// order. Plan state, not the space's: something else may have dropped one since `start`.
    [[nodiscard]] std::vector<core::ClaimId> pending_records() const;

private:
    services::MemoryService* memory_;
    core::CapSet caps_;
    core::PrincipalId with_{};
    PlanRunner steps_;
    std::vector<std::vector<core::ClaimId>> records_;  ///< By Step index.
    std::size_t dropped_in_step_{0};  ///< Records of the Step being applied (or stopped in) already dropped.
    std::optional<services::MemoryError> refusal_;
};

}  // namespace aios::sim

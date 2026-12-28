#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <vector>

#include "aios/core/capability.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/plan.hpp"
#include "aios/core/proposal.hpp"
#include "aios/core/service_contract.hpp"

namespace aios::sim {

/// Runs any Plan Step by Step in its deterministic topological order (roadmap M2.72a). Each
/// Step goes to the Governor on its own, with the user's approval for that Step when the caller
/// has one; the Governor decides whether one is needed and audits the decision. An authorised
/// Step is handed to the caller's apply callback, which commits it through the owning service.
/// The run stops at the first Step apply refuses; nothing already applied is undone.
///
/// The Plan contract is precheck plus per-Step authorisation, not Governor::authorize on the
/// whole Plan: `start` runs Governor::check (shape, contracts, capabilities, total cost, audited
/// as Prechecked, except that a read-only Plan may pass with no record while the audit log is
/// exhausted, as reads may) so nothing runs when the Plan could never finish for those reasons, and each
/// Step is then authorised, and approved when the Governor needs it, as it runs. Approval is
/// per Step on purpose: the user can stop a Plan between Steps, and a later Step that is never
/// approved leaves the earlier ones applied, as a Plan's Steps are independent commits.
class PlanRunner {
public:
    /// Commits one authorised Step (the Plan's Step at `index`); false refuses it and stops the run.
    using Apply = std::function<bool(const core::Authorized<core::StepSpec>& step, std::size_t index)>;

    enum class StartError : std::uint8_t {
        Malformed,  ///< Duplicate Step ids, a bad edge, a cycle, more than kMaxPlanSteps Steps, or an unknown contract.
        OverBudget,  ///< The Steps' budgets plus their contracts' cost bounds exceed what the runner offers (or
                     ///< overflow).
        Busy,        ///< Called from inside an apply callback.
        Denied,      ///< The Governor's preflight refused it otherwise (e.g. a missing capability); see `denial()`.
    };

    enum class RunError : std::uint8_t {
        NothingToRun,   ///< No Plan, or it is finished or stopped.
        WrongApproval,  ///< The approval is not for exactly the next Step (it names another, or a Goal).
        Denied,         ///< The Governor refused the Step; see `denial()`. It can be tried again.
        Refused,        ///< apply refused the authorised Step. The run stops.
        Busy,           ///< Called from inside an apply callback; changes nothing.
    };

    /// Acts with `caps`; `available` is the budget for a whole Plan, spent Step by Step and counted
    /// as the Governor counts it. `contracts` must be the registry the Governor checks against.
    PlanRunner(core::Governor& governor, const core::ContractRegistry& contracts, const core::CapSet& caps,
               core::Budget available);

    // Neither copied nor moved: an assignment from inside an apply callback would replace the
    // cursor the running call still advances.
    PlanRunner(const PlanRunner&) = delete;
    PlanRunner& operator=(const PlanRunner&) = delete;
    PlanRunner(PlanRunner&&) = delete;
    PlanRunner& operator=(PlanRunner&&) = delete;
    ~PlanRunner() = default;

    /// Prechecks the proposed Plan with the Governor (shape, contracts, capabilities, total cost:
    /// Governor::check, M2.72c), orders it and makes its first Step next; replaces any earlier Plan. Each
    /// Step is proposed with this Proposal's label, justification and judge, so its taint
    /// reaches the Governor.
    std::expected<void, StartError> start(core::Proposal<core::Plan> proposal);

    /// The Step the next approval must name, while the Plan runs.
    [[nodiscard]] std::optional<core::StepId> next_step() const;
    /// Its index in the Plan's Steps, while the Plan runs.
    [[nodiscard]] std::optional<std::size_t> next_index() const;

    /// Proposes the next Step to the Governor with `approval` (if any) and the budget the Plan has
    /// left, then applies it. A WrongApproval or Denied Step changes nothing and can be run again.
    /// apply must not call back into this runner (Busy). If apply throws, the run stops (it may
    /// have committed part of the Step) and the exception propagates.
    std::expected<void, RunError> run_next(const std::optional<core::UserApproval>& approval, const Apply& apply);

    /// True once every Step was applied.
    [[nodiscard]] bool done() const;
    /// True once apply refused a Step.
    [[nodiscard]] bool stopped() const { return stopped_; }
    /// Why the Governor refused the last Step it was asked about, if it refused.
    [[nodiscard]] const std::optional<core::Denial>& denial() const { return denial_; }
    /// Indices of the Steps not applied (yet, or ever if the run stopped), in run order.
    [[nodiscard]] std::vector<std::size_t> pending() const;

private:
    [[nodiscard]] bool running() const;

    /// A Step's budget plus its effects' contract cost bounds; Malformed for an unknown contract,
    /// OverBudget when the sum overflows.
    [[nodiscard]] std::expected<core::Budget, StartError> cost_of(const core::StepSpec& step) const;

    core::Governor* governor_;
    const core::ContractRegistry* contracts_;  ///< The Governor's registry, to count costs as it does.
    core::CapSet caps_;
    core::Budget available_;
    core::Budget remaining_{};  ///< What the running Plan has left; each authorised Step spends its cost.
    bool applying_{false};
    std::optional<core::Proposal<core::Plan>> plan_;
    std::vector<std::size_t> order_;
    std::size_t next_{0};
    bool stopped_{false};
    std::optional<core::Denial> denial_;
};

}  // namespace aios::sim

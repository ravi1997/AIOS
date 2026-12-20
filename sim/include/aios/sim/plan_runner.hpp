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

namespace aios::sim {

/// Runs any Plan Step by Step in its deterministic topological order (roadmap M2.72a). Each
/// Step goes to the Governor on its own, with the user's approval for that Step when the caller
/// has one; the Governor decides whether one is needed and audits the decision. An authorised
/// Step is handed to the caller's apply callback, which commits it through the owning service.
/// The run stops at the first Step apply refuses; nothing already applied is undone.
class PlanRunner {
public:
    /// Commits one authorised Step (the Plan's Step at `index`); false refuses it and stops the run.
    using Apply = std::function<bool(const core::Authorized<core::StepSpec>& step, std::size_t index)>;

    enum class StartError : std::uint8_t {
        Malformed,  ///< Duplicate Step ids, a bad edge or a cycle: no topological order.
    };

    enum class RunError : std::uint8_t {
        NothingToRun,   ///< No Plan, or it is finished or stopped.
        WrongApproval,  ///< The approval is not for exactly the next Step (it names another, or a Goal).
        Denied,         ///< The Governor refused the Step; see `denial()`. It can be tried again.
        Refused,        ///< apply refused the authorised Step. The run stops.
    };

    /// Acts with `caps`, offering each Step `available` budget.
    PlanRunner(core::Governor& governor, const core::CapSet& caps, core::Budget available);

    /// Orders the proposed Plan and makes its first Step next; replaces any earlier Plan. Each
    /// Step is proposed with this Proposal's label, justification and judge, so its taint
    /// reaches the Governor.
    std::expected<void, StartError> start(core::Proposal<core::Plan> proposal);

    /// The Step the next approval must name, while the Plan runs.
    [[nodiscard]] std::optional<core::StepId> next_step() const;
    /// Its index in the Plan's Steps, while the Plan runs.
    [[nodiscard]] std::optional<std::size_t> next_index() const;

    /// Proposes the next Step to the Governor with `approval` (if any), then applies it. A
    /// WrongApproval or Denied Step changes nothing and can be run again.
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

    core::Governor* governor_;
    core::CapSet caps_;
    core::Budget available_;
    std::optional<core::Proposal<core::Plan>> plan_;
    std::vector<std::size_t> order_;
    std::size_t next_{0};
    bool stopped_{false};
    std::optional<core::Denial> denial_;
};

}  // namespace aios::sim

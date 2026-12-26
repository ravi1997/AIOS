#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <vector>

#include "aios/core/cap_table.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/sim/plan_runner.hpp"

namespace aios::sim {

/// Runs a `KnowledgeService::close_tree_plan` (roadmap M2.68): closes a scope tree Step by Step,
/// children first, each Step only with the user's approval for that Step. Every close is
/// Irreversible, so the Governor requires the approval and audits who gave it, unless a standing
/// grant covers the close: then the audit record names the grant's authority (Allowed, no
/// approver), though the runner still demands the Step's approval. TODO(roadmap M1.7): record
/// that approver too once approvals are signed. The runner stops at the first Step the Governor
/// denies or Knowledge refuses, and reports which scopes it has not closed; nothing it already
/// closed is undone. It acts with the capabilities in its config.
class CloseTreeRunner {
public:
    struct Config {
        core::CapSet caps;                  ///< Read, Write and Delegate on every scope of the tree.
        core::ClaimId first_retraction_id;  ///< Retractions use this id and count up.
    };

    enum class RunError : std::uint8_t {
        NothingToRun,  ///< No plan, or it is finished or stopped.
        Denied,        ///< The approval is not for exactly this Step, or the Governor refused.
        Refused,       ///< Knowledge refused the close; see `refusal()`. The runner stops.
    };

    CloseTreeRunner(core::Governor& governor, const core::ContractRegistry& contracts,
                    services::KnowledgeService& knowledge, core::CapTable& table, Config config);

    /// Plans closing the tree rooted at `scope` for `goal`, Step ids from `first`; replaces any
    /// earlier plan. Refusals are close_tree_plan's, then the Governor's preflight of the whole
    /// Plan (MissingCapability, AuditUnavailable, PlanTooLarge; see `denial()`), before any Step runs.
    std::expected<void, services::KnowledgeError> start(core::ObjectId scope, core::GoalId goal, core::StepId first);

    /// The Step the next approval must name, while the plan runs.
    [[nodiscard]] std::optional<core::StepId> next_step() const;
    /// The scope the next Step closes, while the plan runs.
    [[nodiscard]] std::optional<core::ObjectId> next_scope() const;

    /// Authorises the next Step with `approval` and closes its scope at `now`. The approval must
    /// name exactly this Step (no Goal), even when a standing grant would let the Governor allow
    /// the close without one; the Governor then audits the close as Allowed under that grant. A denied Step can be
    /// approved again; a refused one stops the run. An exception from the Step (allocation, or
    /// close_scope throwing) also ends the run, since a close may have committed part-way: it is
    /// rethrown, and `approve` then returns NothingToRun (review of #639).
    std::expected<void, RunError> approve(core::UserApproval approval, core::Instant now);

    /// True once every Step has closed its scope.
    [[nodiscard]] bool done() const;
    /// The Governor's denial of the last Step, or of the whole Plan when `start` failed its preflight.
    [[nodiscard]] const std::optional<core::Denial>& denial() const { return steps_.denial(); }
    /// Why Knowledge refused the Step the run stopped at, if it stopped.
    [[nodiscard]] const std::optional<services::KnowledgeError>& refusal() const { return refusal_; }
    /// The planned scopes this runner has not closed (yet, or ever if the run stopped), in plan
    /// order. This is the plan's remaining suffix, not the scopes' state: something else may have
    /// closed one since `start`. Ask Knowledge for a scope's state.
    [[nodiscard]] std::vector<core::ObjectId> pending_scopes() const;

private:
    services::KnowledgeService* knowledge_;
    core::CapTable* table_;
    Config config_;
    std::uint64_t next_retraction_;
    PlanRunner steps_;                             ///< Orders the Steps, proposes each to the Governor (M2.72b).
    std::vector<services::TreeClosing> closings_;  ///< By Step index.
    std::optional<services::KnowledgeError> refusal_;
};

}  // namespace aios::sim

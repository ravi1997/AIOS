#include "aios/sim/unshare_all_runner.hpp"

#include <optional>
#include <utility>

namespace aios::sim {

namespace {

// What the runner makes available to each Step; the plan's Steps ask for far less.
constexpr core::Budget kUnshareBudget{1'000'000, 1'000'000, 1'000'000};

/// A failed PlanRunner::start in Memory's codes (M2.72c review): the Governor's preflight denial
/// when there is one, so a missing capability or an exhausted audit log is not reported as a
/// Plan that is too large.
services::MemoryError::Code start_refusal(PlanRunner::StartError error, const std::optional<core::Denial>& denial) {
    using Code = services::MemoryError::Code;
    if (denial) {
        switch (denial->reason) {
            case core::DenialReason::MissingCapability: return Code::MissingCapability;
            case core::DenialReason::AuditUnavailable: return Code::AuditUnavailable;
            case core::DenialReason::MalformedPlan:
            case core::DenialReason::OverBudget: return Code::PlanTooLarge;
            default: return Code::NotAuthorized;
        }
    }
    return error == PlanRunner::StartError::Busy ? Code::NotAuthorized : Code::PlanTooLarge;
}

}  // namespace

UnshareAllRunner::UnshareAllRunner(core::Governor& governor, const core::ContractRegistry& contracts,
                                   services::MemoryService& memory, const core::CapSet& caps)
    : memory_(&memory), caps_(caps), steps_(governor, contracts, caps, kUnshareBudget) {}

std::expected<void, services::MemoryError> UnshareAllRunner::start(core::ObjectId space, core::PrincipalId with,
                                                                   core::GoalId goal, core::StepId first) {
    auto planned = memory_->unshare_all_plan(caps_, space, with, goal, first);
    if (!planned) {
        return std::unexpected(planned.error());
    }
    // Memory built this Plan from its own grants: no model output is in it.
    if (auto started = steps_.start(core::Proposal<core::Plan>{planned->plan, {}, {}, core::kTrusted, {}, {}});
        !started) {
        return std::unexpected(services::MemoryError{start_refusal(started.error(), steps_.denial())});
    }
    with_ = with;
    records_ = std::move(planned->records);
    dropped_in_step_ = 0;
    refusal_.reset();
    return {};
}

std::expected<void, UnshareAllRunner::RunError> UnshareAllRunner::run_next(
    const std::optional<core::UserApproval>& approval) {
    const auto ran = steps_.run_next(approval, [&](const core::Authorized<core::StepSpec>& auth, std::size_t index) {
        dropped_in_step_ = 0;
        for (const core::ClaimId id : records_[index]) {
            if (auto dropped = memory_->unshare(auth, id, with_); !dropped) {
                refusal_ = dropped.error();
                return false;
            }
            ++dropped_in_step_;  // cannot throw, so progress is never lost after a commit
        }
        dropped_in_step_ = 0;  // the Step is done; PlanRunner moves past it
        return true;
    });
    if (ran) {
        return {};
    }
    switch (ran.error()) {
        case PlanRunner::RunError::NothingToRun: return std::unexpected(RunError::NothingToRun);
        case PlanRunner::RunError::WrongApproval:
        case PlanRunner::RunError::Busy: return std::unexpected(RunError::WrongApproval);
        case PlanRunner::RunError::Denied: return std::unexpected(RunError::Denied);
        case PlanRunner::RunError::Refused: break;
    }
    return std::unexpected(RunError::Refused);
}

std::vector<core::ClaimId> UnshareAllRunner::pending_records() const {
    std::vector<core::ClaimId> out;
    bool first = true;
    for (const std::size_t index : steps_.pending()) {
        // Only the first pending Step can be part done (the one a refusal or exception stopped in).
        const std::size_t skip = first ? dropped_in_step_ : 0;
        first = false;
        const std::vector<core::ClaimId>& ids = records_[index];
        out.insert(out.end(), ids.begin() + static_cast<std::ptrdiff_t>(skip), ids.end());
    }
    return out;
}

}  // namespace aios::sim

#include "aios/sim/unshare_all_runner.hpp"

#include <utility>

namespace aios::sim {

namespace {

// What the runner makes available to each Step; the plan's Steps ask for far less.
constexpr core::Budget kUnshareBudget{1'000'000, 1'000'000, 1'000'000};

}  // namespace

UnshareAllRunner::UnshareAllRunner(core::Governor& governor, services::MemoryService& memory, const core::CapSet& caps)
    : memory_(&memory), caps_(caps), steps_(governor, caps, kUnshareBudget) {}

std::expected<void, services::MemoryError> UnshareAllRunner::start(core::ObjectId space, core::PrincipalId with,
                                                                   core::GoalId goal, core::StepId first) {
    auto planned = memory_->unshare_all_plan(caps_, space, with, goal, first);
    if (!planned) {
        return std::unexpected(planned.error());
    }
    // Memory built this Plan from its own grants: no model output is in it.
    if (!steps_.start(core::Proposal<core::Plan>{planned->plan, {}, {}, core::kTrusted, {}, {}})) {
        return std::unexpected(services::MemoryError{services::MemoryError::Code::PlanTooLarge});
    }
    with_ = with;
    records_ = std::move(planned->records);
    dropped_.clear();
    refusal_.reset();
    return {};
}

std::expected<void, UnshareAllRunner::RunError> UnshareAllRunner::run_next(
    const std::optional<core::UserApproval>& approval) {
    const auto ran = steps_.run_next(approval, [&](const core::Authorized<core::StepSpec>& auth, std::size_t index) {
        for (const core::ClaimId id : records_[index]) {
            if (auto dropped = memory_->unshare(auth, id, with_); !dropped) {
                refusal_ = dropped.error();
                return false;
            }
            dropped_.insert(id);
        }
        return true;
    });
    if (ran) {
        return {};
    }
    switch (ran.error()) {
        case PlanRunner::RunError::NothingToRun: return std::unexpected(RunError::NothingToRun);
        case PlanRunner::RunError::WrongApproval: return std::unexpected(RunError::WrongApproval);
        case PlanRunner::RunError::Denied: return std::unexpected(RunError::Denied);
        case PlanRunner::RunError::Refused: break;
    }
    return std::unexpected(RunError::Refused);
}

std::vector<core::ClaimId> UnshareAllRunner::pending_records() const {
    std::vector<core::ClaimId> out;
    for (const std::size_t index : steps_.pending()) {
        for (const core::ClaimId id : records_[index]) {
            if (!dropped_.contains(id)) {
                out.push_back(id);
            }
        }
    }
    return out;
}

}  // namespace aios::sim

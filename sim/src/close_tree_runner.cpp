#include "aios/sim/close_tree_runner.hpp"

#include <optional>
#include <utility>

namespace aios::sim {

namespace {

// What the runner makes available to each Step; the plan's Steps ask for far less.
constexpr core::Budget kCloseBudget{1'000'000, 1'000'000, 1'000'000};

/// A failed PlanRunner::start in Knowledge's codes (M2.72c review): the Governor's preflight denial
/// when there is one, so a missing capability or an exhausted audit log is not reported as a
/// Plan that is too large.
services::KnowledgeError::Code start_refusal(PlanRunner::StartError error, const std::optional<core::Denial>& denial) {
    using Code = services::KnowledgeError::Code;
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

CloseTreeRunner::CloseTreeRunner(core::Governor& governor, const core::ContractRegistry& contracts,
                                 services::KnowledgeService& knowledge, core::CapTable& table, Config config)
    : knowledge_(&knowledge),
      table_(&table),
      config_(config),
      next_retraction_(config.first_retraction_id.v),
      steps_(governor, contracts, config.caps, kCloseBudget) {}

std::expected<void, services::KnowledgeError> CloseTreeRunner::start(core::ObjectId scope, core::GoalId goal,
                                                                     core::StepId first) {
    auto planned = knowledge_->close_tree_plan(config_.caps, scope, goal, first);
    if (!planned) {
        return std::unexpected(planned.error());
    }
    // Knowledge built this Plan from what it holds: no model output is in it.
    if (auto started = steps_.start(core::Proposal<core::Plan>{planned->plan, {}, {}, core::kTrusted, {}, {}});
        !started) {
        return std::unexpected(services::KnowledgeError{start_refusal(started.error(), steps_.denial()), std::nullopt});
    }
    closings_ = std::move(planned->closings);
    refusal_.reset();
    return {};
}

std::optional<core::StepId> CloseTreeRunner::next_step() const {
    return steps_.next_step();
}

std::optional<core::ObjectId> CloseTreeRunner::next_scope() const {
    const auto index = steps_.next_index();
    if (!index.has_value()) {
        return std::nullopt;
    }
    return closings_[*index].scope;
}

std::expected<void, CloseTreeRunner::RunError> CloseTreeRunner::approve(core::UserApproval approval,
                                                                        core::Instant now) {
    if (!steps_.next_index().has_value()) {
        return std::unexpected(RunError::NothingToRun);
    }
    const auto ran = steps_.run_next(approval, [&](const core::Authorized<core::StepSpec>& auth, std::size_t index) {
        const services::TreeClosing& closing = closings_[index];
        std::vector<services::ScopeRetraction> retractions;
        retractions.reserve(closing.targets.size());
        for (const core::ClaimId target : closing.targets) {
            retractions.push_back(services::ScopeRetraction{target, core::ClaimId{next_retraction_++}});
        }
        if (auto closed = knowledge_->close_scope(auth, *table_, closing.scope, retractions, now); !closed) {
            refusal_ = closed.error();
            return false;
        }
        return true;
    });
    if (ran) {
        return {};
    }
    switch (ran.error()) {
        case PlanRunner::RunError::NothingToRun: return std::unexpected(RunError::NothingToRun);
        case PlanRunner::RunError::Refused: return std::unexpected(RunError::Refused);
        case PlanRunner::RunError::WrongApproval:
        case PlanRunner::RunError::Denied:
        case PlanRunner::RunError::Busy: break;
    }
    return std::unexpected(RunError::Denied);
}

bool CloseTreeRunner::done() const {
    return steps_.done();
}

std::vector<core::ObjectId> CloseTreeRunner::pending_scopes() const {
    std::vector<core::ObjectId> out;
    for (const std::size_t index : steps_.pending()) {
        out.push_back(closings_[index].scope);
    }
    return out;
}

}  // namespace aios::sim

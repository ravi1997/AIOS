#include "aios/sim/close_tree_runner.hpp"

#include <utility>

namespace aios::sim {

namespace {

// What the runner makes available to each Step; the plan's Steps ask for far less.
constexpr core::Budget kCloseBudget{1'000'000, 1'000'000, 1'000'000};

}  // namespace

CloseTreeRunner::CloseTreeRunner(core::Governor& governor, services::KnowledgeService& knowledge, core::CapTable& table,
                                 Config config)
    : governor_(&governor),
      knowledge_(&knowledge),
      table_(&table),
      config_(config),
      next_retraction_(config.first_retraction_id.v) {}

std::expected<void, services::KnowledgeError> CloseTreeRunner::start(core::ObjectId scope, core::GoalId goal,
                                                                     core::StepId first) {
    auto planned = knowledge_->close_tree_plan(config_.caps, scope, goal, first);
    if (!planned) {
        return std::unexpected(planned.error());
    }
    plan_ = std::move(*planned);
    next_ = 0;
    refusal_.reset();
    return {};
}

const services::CloseTreePlan* CloseTreeRunner::running() const {
    if (!plan_.has_value() || refusal_.has_value()) {
        return nullptr;
    }
    const services::CloseTreePlan& plan = *plan_;
    return next_ < plan.plan.steps.size() ? &plan : nullptr;
}

std::optional<core::StepId> CloseTreeRunner::next_step() const {
    const services::CloseTreePlan* plan = running();
    if (plan == nullptr) {
        return std::nullopt;
    }
    return plan->plan.steps[next_].id;
}

std::optional<core::ObjectId> CloseTreeRunner::next_scope() const {
    const services::CloseTreePlan* plan = running();
    if (plan == nullptr) {
        return std::nullopt;
    }
    return plan->closings[next_].scope;
}

std::expected<void, CloseTreeRunner::RunError> CloseTreeRunner::approve(core::UserApproval approval,
                                                                        core::Instant now) {
    const services::CloseTreePlan* plan = running();
    if (plan == nullptr) {
        return std::unexpected(RunError::NothingToRun);
    }
    const core::StepSpec& spec = plan->plan.steps[next_];
    const services::TreeClosing& closing = plan->closings[next_];
    // The runner's contract is one approval per Step, whatever the policy: a standing grant may
    // let the Governor allow the close without asking, but the runner still refuses an approval
    // that is not for exactly this Step. A whole-Goal approval is refused too: the Governor only
    // credits Step approvals on a single Step.
    if (approval.step != spec.id || approval.goal.has_value()) {
        return std::unexpected(RunError::Denied);
    }
    const auto auth = governor_->authorize(core::Proposal<core::StepSpec>{spec, {}, {}, core::kTrusted, {}, {}},
                                           config_.caps, kCloseBudget, approval);
    if (!auth) {
        return std::unexpected(RunError::Denied);
    }
    std::vector<services::ScopeRetraction> retractions;
    retractions.reserve(closing.targets.size());
    for (const core::ClaimId target : closing.targets) {
        retractions.push_back(services::ScopeRetraction{target, core::ClaimId{next_retraction_++}});
    }
    if (auto closed = knowledge_->close_scope(*auth, *table_, closing.scope, retractions, now); !closed) {
        refusal_ = closed.error();
        return std::unexpected(RunError::Refused);
    }
    ++next_;
    return {};
}

bool CloseTreeRunner::done() const {
    return plan_.has_value() && next_ == plan_.value().plan.steps.size();
}

std::vector<core::ObjectId> CloseTreeRunner::pending_scopes() const {
    std::vector<core::ObjectId> out;
    if (plan_.has_value()) {
        const services::CloseTreePlan& plan = *plan_;
        for (std::size_t i = next_; i < plan.closings.size(); ++i) {
            out.push_back(plan.closings[i].scope);
        }
    }
    return out;
}

}  // namespace aios::sim

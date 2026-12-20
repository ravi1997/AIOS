#include "aios/sim/plan_runner.hpp"

#include <utility>

namespace aios::sim {

PlanRunner::PlanRunner(core::Governor& governor, const core::CapSet& caps, core::Budget available)
    : governor_(&governor), caps_(caps), available_(available) {}

std::expected<void, PlanRunner::StartError> PlanRunner::start(core::Proposal<core::Plan> proposal) {
    auto order = core::topological_order(proposal.value);
    if (!order.has_value()) {
        return std::unexpected(StartError::Malformed);
    }
    plan_ = std::move(proposal);
    order_ = std::move(*order);
    next_ = 0;
    stopped_ = false;
    denial_.reset();
    return {};
}

bool PlanRunner::running() const {
    return plan_.has_value() && !stopped_ && next_ < order_.size();
}

std::optional<std::size_t> PlanRunner::next_index() const {
    if (!running()) {
        return std::nullopt;
    }
    return order_[next_];
}

std::optional<core::StepId> PlanRunner::next_step() const {
    const auto index = next_index();
    if (!index.has_value() || !plan_.has_value()) {
        return std::nullopt;
    }
    const core::Plan& plan = plan_->value;
    return plan.steps[*index].id;
}

std::expected<void, PlanRunner::RunError> PlanRunner::run_next(const std::optional<core::UserApproval>& approval,
                                                               const Apply& apply) {
    const auto index = next_index();
    if (!index.has_value() || !plan_.has_value()) {
        return std::unexpected(RunError::NothingToRun);
    }
    const core::Proposal<core::Plan>& proposed = *plan_;
    const core::StepSpec& spec = proposed.value.steps[*index];
    if (approval.has_value()) {
        const core::UserApproval& given = *approval;
        if (given.step != spec.id || given.goal.has_value()) {
            return std::unexpected(RunError::WrongApproval);
        }
    }
    auto auth = governor_->authorize(core::Proposal<core::StepSpec>{spec, proposed.confidence, proposed.justification,
                                                                    proposed.label, spec.budget, proposed.judge},
                                     caps_, available_, approval);
    if (!auth.has_value()) {
        denial_ = auth.error();
        return std::unexpected(RunError::Denied);
    }
    denial_.reset();
    if (!apply(*auth, *index)) {
        stopped_ = true;
        return std::unexpected(RunError::Refused);
    }
    ++next_;
    return {};
}

bool PlanRunner::done() const {
    return plan_.has_value() && !stopped_ && next_ == order_.size();
}

std::vector<std::size_t> PlanRunner::pending() const {
    if (!plan_.has_value()) {
        return {};
    }
    return {order_.begin() + static_cast<std::ptrdiff_t>(next_), order_.end()};
}

}  // namespace aios::sim

#include "aios/sim/plan_runner.hpp"

#include <utility>

#include "aios/core/budget.hpp"

namespace aios::sim {

PlanRunner::PlanRunner(core::Governor& governor, const core::ContractRegistry& contracts, const core::CapSet& caps,
                       core::Budget available)
    : governor_(&governor), contracts_(&contracts), caps_(caps), available_(available) {}

std::expected<core::Budget, PlanRunner::StartError> PlanRunner::cost_of(const core::StepSpec& step) const {
    // The Governor's rule 6: the Step's own budget plus each effect's contract cost bound.
    core::Budget cost = step.budget;
    for (const core::Effect& effect : step.effects) {
        const core::ServiceContract* contract = contracts_->find(effect.contract.view());
        if (contract == nullptr) {
            return std::unexpected(StartError::Malformed);
        }
        const auto sum = core::checked_add(cost, contract->cost_bound);
        if (!sum.has_value()) {
            return std::unexpected(StartError::OverBudget);
        }
        cost = *sum;
    }
    return cost;
}

namespace {

/// Marks the runner busy for one apply call, whatever way it ends.
class Applying {
public:
    explicit Applying(bool& flag) noexcept : flag_(&flag) { *flag_ = true; }
    ~Applying() { *flag_ = false; }
    Applying(const Applying&) = delete;
    Applying& operator=(const Applying&) = delete;
    Applying(Applying&&) = delete;
    Applying& operator=(Applying&&) = delete;

private:
    bool* flag_;
};

}  // namespace

std::expected<void, PlanRunner::StartError> PlanRunner::start(core::Proposal<core::Plan> proposal) {
    if (applying_) {
        return std::unexpected(StartError::Busy);
    }
    denial_.reset();  // a failed start reports only its own denial
    // The Governor's preflight (M1.9): shape, contracts, capabilities and the whole Plan's cost,
    // audited as Prechecked. Each Step is still authorised, with its own approval, as it runs.
    if (auto checked = governor_->check(proposal, caps_, available_); !checked) {
        denial_ = checked.error();
        switch (checked.error().reason) {
            case core::DenialReason::MalformedPlan:
            case core::DenialReason::UnknownContract:
            case core::DenialReason::ContractMismatch:
            case core::DenialReason::Privileged: return std::unexpected(StartError::Malformed);
            case core::DenialReason::OverBudget: return std::unexpected(StartError::OverBudget);
            default: return std::unexpected(StartError::Denied);
        }
    }
    auto order = core::topological_order(proposal.value);
    if (!order.has_value()) {
        return std::unexpected(StartError::Malformed);
    }
    plan_ = std::move(proposal);
    order_ = std::move(*order);
    remaining_ = available_;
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
    if (applying_) {
        return std::unexpected(RunError::Busy);
    }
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
                                     caps_, remaining_, approval);
    if (!auth.has_value()) {
        denial_ = auth.error();
        return std::unexpected(RunError::Denied);
    }
    denial_.reset();
    // Whatever apply does, this Step's cost is spent: the Governor authorised it against
    // remaining_, so remaining_ covers it. start checked the contracts, so the cost is known.
    const core::Budget cost = cost_of(spec).value_or(remaining_);
    remaining_ = core::Budget{remaining_.cpu_ns - cost.cpu_ns, remaining_.memory_bytes - cost.memory_bytes,
                              remaining_.tokens - cost.tokens};
    bool applied = false;
    {
        const Applying busy{applying_};
        try {
            applied = apply(*auth, *index);
        } catch (...) {
            // It may have committed part of the Step: stop rather than let a retry repeat it.
            stopped_ = true;
            throw;
        }
    }
    if (!applied) {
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

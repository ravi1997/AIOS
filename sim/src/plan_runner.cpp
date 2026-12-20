#include "aios/sim/plan_runner.hpp"

#include <utility>

#include "aios/core/budget.hpp"

namespace aios::sim {

PlanRunner::PlanRunner(core::Governor& governor, const core::CapSet& caps, core::Budget available)
    : governor_(&governor), caps_(caps), available_(available) {}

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
    // The same shape rule the Governor's whole-Plan check applies (M1.5c2c3), kMaxPlanSteps included.
    if (!core::well_formed(proposal.value)) {
        return std::unexpected(StartError::Malformed);
    }
    // The Plan as a whole must fit what the runner offers, as the whole-Plan check requires.
    core::Budget total{};
    for (const core::StepSpec& step : proposal.value.steps) {
        const auto sum = core::checked_add(total, step.budget);
        if (!sum.has_value() || !available_.covers(*sum)) {
            return std::unexpected(StartError::OverBudget);
        }
        total = *sum;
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
    // Whatever apply does, this Step's budget is spent: the Governor authorised it.
    remaining_ =
        core::Budget{remaining_.cpu_ns - spec.budget.cpu_ns, remaining_.memory_bytes - spec.budget.memory_bytes,
                     remaining_.tokens - spec.budget.tokens};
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

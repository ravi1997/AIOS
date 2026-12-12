#include "aios/sim/budget_broker.hpp"

#include <algorithm>
#include <ranges>

namespace aios::sim {
namespace {

// Component-wise a - b, where the caller has checked a covers b.
core::Budget minus(const core::Budget& a, const core::Budget& b) noexcept {
    return core::Budget{a.cpu_ns - b.cpu_ns, a.memory_bytes - b.memory_bytes, a.tokens - b.tokens};
}

core::Budget min_of(const core::Budget& a, const core::Budget& b) noexcept {
    return core::Budget{std::min(a.cpu_ns, b.cpu_ns), std::min(a.memory_bytes, b.memory_bytes),
                        std::min(a.tokens, b.tokens)};
}

}  // namespace

std::expected<void, BrokerError> BudgetBroker::submit(const BudgetRequest& request) {
    if (request.goal == core::GoalId{}) {
        return std::unexpected(BrokerError::NoGoal);
    }
    if (request.need == core::Budget{}) {
        return std::unexpected(BrokerError::EmptyRequest);
    }
    const bool waiting =
        std::ranges::any_of(waiting_, [&](const Waiting& w) { return w.request.goal == request.goal; });
    if (waiting || grants_.contains(request.goal)) {
        return std::unexpected(BrokerError::Duplicate);
    }
    if (!pool_.covers(request.need)) {
        return std::unexpected(BrokerError::ExceedsPool);
    }
    waiting_.push_back(Waiting{request, next_seq_++});
    return {};
}

std::vector<BudgetGrant> BudgetBroker::allocate() {
    std::ranges::sort(waiting_, [](const Waiting& a, const Waiting& b) {
        if (a.request.priority != b.request.priority) {
            return a.request.priority > b.request.priority;
        }
        return a.seq < b.seq;
    });
    std::vector<BudgetGrant> out;
    std::vector<Waiting> still;
    for (const Waiting& w : waiting_) {
        if (available_.covers(w.request.need)) {
            available_ = minus(available_, w.request.need);
            grants_.emplace(w.request.goal, w.request.need);
            out.push_back(BudgetGrant{w.request.goal, w.request.need});
        } else {
            still.push_back(w);
        }
    }
    waiting_ = std::move(still);
    return out;
}

core::Budget BudgetBroker::release(core::GoalId goal, const core::Budget& amount) {
    const auto it = grants_.find(goal);
    if (it == grants_.end()) {
        return core::Budget{};
    }
    const core::Budget back = min_of(it->second, amount);
    it->second = minus(it->second, back);
    available_ = available_ + back;  // never exceeds the pool: back came out of it
    if (it->second == core::Budget{}) {
        grants_.erase(it);
    }
    return back;
}

std::optional<core::Budget> BudgetBroker::granted(core::GoalId goal) const {
    const auto it = grants_.find(goal);
    if (it == grants_.end()) {
        return std::nullopt;
    }
    return it->second;
}

}  // namespace aios::sim

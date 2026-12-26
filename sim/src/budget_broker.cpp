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
    waiting_.push_back(Waiting{request, next_seq_++, 0});
    return {};
}

std::vector<BudgetGrant> BudgetBroker::allocate() {
    const auto effective_priority = [](const Waiting& w) {
        return std::min(static_cast<unsigned>(Priority::Interactive),
                        static_cast<unsigned>(w.request.priority) + w.age);
    };
    std::ranges::sort(waiting_, [&](const Waiting& a, const Waiting& b) {
        const auto ap = effective_priority(a);
        const auto bp = effective_priority(b);
        return ap != bp ? ap > bp : a.seq < b.seq;
    });
    // Stage everything, then commit with non-throwing swaps, so an allocation failure leaves the
    // broker exactly as it was (strong guarantee): no budget spent without a grant, no grant
    // still waiting to be charged again.
    std::vector<BudgetGrant> out;
    std::vector<Waiting> still;
    std::map<core::GoalId, core::Budget> grants = grants_;
    core::Budget available = available_;
    bool reserved = false;
    for (Waiting w : waiting_) {
        if (!reserved && available.covers(w.request.need)) {
            grants.emplace(w.request.goal, w.request.need);
            out.push_back(BudgetGrant{w.request.goal, w.request.need});
            available = minus(available, w.request.need);
        } else {
            // Once a request has aged fully, keep the remaining capacity for it. Otherwise
            // smaller newcomers could continually spend partial releases before it can fit.
            reserved = reserved || w.age == kMaxWaitingAge;
            if (w.age < kMaxWaitingAge) {
                ++w.age;
            }
            still.push_back(w);
        }
    }
    grants_.swap(grants);
    waiting_.swap(still);
    available_ = available;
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

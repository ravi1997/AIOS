#pragma once

#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <vector>

#include "aios/core/budget.hpp"
#include "aios/core/id.hpp"

namespace aios::sim {

/// How urgently a Goal wants resources. An AI scheduler may propose it; the broker only obeys
/// the order, so the worst a bad priority can do is reorder Goals within the fixed pool.
enum class Priority : std::uint8_t { Background = 0, Normal = 1, Interactive = 2 };

struct BudgetRequest {
    core::GoalId goal;
    Priority priority{Priority::Normal};
    core::Budget need;
};

struct BudgetGrant {
    core::GoalId goal;
    core::Budget budget;
};

enum class BrokerError : std::uint8_t {
    NoGoal,        ///< The request names goal 0.
    EmptyRequest,  ///< The request asks for nothing.
    Duplicate,     ///< The Goal already waits or already holds a grant.
    ExceedsPool,   ///< More than the whole pool: it could never be served.
};

/// Deterministic broker for a fixed resource pool (M8.2a). Requests wait until `allocate`,
/// which serves them by priority, then submission order, granting every one that fits in
/// what is left. Each unsuccessful allocation pass raises a waiting Goal's effective priority
/// by one (up to Interactive). After two missed passes it reserves the remaining pool if it
/// cannot fit, so a stream of newcomers cannot starve it while holders return their grants.
/// No grant is preempted. A Goal holds at most one grant and returns budget with `release`.
/// TODO(roadmap M8.2b2): grants become scheduling-context capabilities.
class BudgetBroker {
public:
    explicit BudgetBroker(core::Budget pool) noexcept : pool_(pool), available_(pool) {}

    std::expected<void, BrokerError> submit(const BudgetRequest& request);

    /// Serves waiting requests that fit, highest priority first, and returns the new grants.
    std::vector<BudgetGrant> allocate();

    /// Returns up to `amount` of `goal`'s grant to the pool and reports what was returned.
    /// A grant reduced to nothing ends.
    core::Budget release(core::GoalId goal, const core::Budget& amount);

    [[nodiscard]] core::Budget available() const noexcept { return available_; }
    [[nodiscard]] std::optional<core::Budget> granted(core::GoalId goal) const;
    [[nodiscard]] std::size_t pending() const noexcept { return waiting_.size(); }

private:
    static constexpr std::uint8_t kMaxWaitingAge = 2;

    struct Waiting {
        BudgetRequest request;
        std::uint64_t seq{0};
        std::uint8_t age{0};
    };

    core::Budget pool_;
    core::Budget available_;
    std::vector<Waiting> waiting_;
    std::map<core::GoalId, core::Budget> grants_;
    std::uint64_t next_seq_{0};
};

}  // namespace aios::sim

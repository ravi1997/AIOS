#include "aios/core/plan.hpp"

#include <algorithm>
#include <functional>
#include <queue>

namespace aios::core {

std::optional<std::vector<std::size_t>> topological_order(const Plan& plan) {
    const std::size_t n = plan.steps.size();
    std::vector<StepId> ids;
    ids.reserve(n);
    for (const auto& s : plan.steps) {
        ids.push_back(s.id);
    }
    std::ranges::sort(ids);
    if (std::ranges::adjacent_find(ids) != ids.end()) {
        return std::nullopt;  // duplicate Step ids
    }

    std::vector<std::vector<std::size_t>> out(n);
    std::vector<std::size_t> indegree(n, 0);
    for (const auto& e : plan.edges) {
        if (e.before >= n || e.after >= n || e.before == e.after) {
            return std::nullopt;
        }
        out[e.before].push_back(e.after);
        ++indegree[e.after];
    }

    std::priority_queue<std::size_t, std::vector<std::size_t>, std::greater<>> ready;
    for (std::size_t i = 0; i < n; ++i) {
        if (indegree[i] == 0) {
            ready.push(i);
        }
    }
    std::vector<std::size_t> order;
    order.reserve(n);
    while (!ready.empty()) {
        const std::size_t i = ready.top();
        ready.pop();
        order.push_back(i);
        for (const std::size_t j : out[i]) {
            if (--indegree[j] == 0) {
                ready.push(j);
            }
        }
    }
    if (order.size() != n) {
        return std::nullopt;  // a cycle
    }
    return order;
}

}  // namespace aios::core

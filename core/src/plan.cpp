#include "aios/core/plan.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <queue>
#include <string_view>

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

bool well_formed(const Plan& plan) noexcept {
    const std::size_t n = plan.steps.size();
    if (n > kMaxPlanSteps) {
        return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            if (plan.steps[i].id == plan.steps[j].id) {
                return false;  // duplicate Step ids
            }
        }
    }
    std::array<std::size_t, kMaxPlanSteps> indegree{};
    for (const auto& e : plan.edges) {
        if (e.before >= n || e.after >= n || e.before == e.after) {
            return false;
        }
        ++indegree[e.after];
    }
    // Kahn's algorithm over a bitmask of Steps not yet placed: remove any Step with no
    // remaining predecessor, until none is left (a DAG) or none can be removed (a cycle).
    std::uint64_t left = n == kMaxPlanSteps ? ~std::uint64_t{0} : (std::uint64_t{1} << n) - 1;
    static_assert(kMaxPlanSteps <= 64, "the mask holds one bit per Step");
    while (left != 0) {
        bool progressed = false;
        for (std::size_t i = 0; i < n; ++i) {
            if (((left >> i) & 1U) == 0 || indegree[i] != 0) {
                continue;
            }
            left &= ~(std::uint64_t{1} << i);
            progressed = true;
            for (const auto& e : plan.edges) {
                if (e.before == i) {
                    --indegree[e.after];
                }
            }
        }
        if (!progressed) {
            return false;  // a cycle
        }
    }
    return true;
}

namespace {

void put(Sha256& h, std::uint64_t v) {
    std::array<std::uint8_t, 8> b{};
    for (std::size_t i = 0; i < b.size(); ++i) {
        b[i] = static_cast<std::uint8_t>(v >> (8U * i));
    }
    h.update(b);
}

void put(Sha256& h, std::string_view text) {
    put(h, text.size());
    h.update(text);
}

}  // namespace

Digest plan_digest(const Plan& plan) {
    Sha256 h;
    bool guarded = false;
    put(h, plan.goal.v);
    put(h, plan.steps.size());
    for (const auto& s : plan.steps) {
        put(h, s.id.v);
        put(h, s.name);
        put(h, s.budget.cpu_ns);
        put(h, s.budget.memory_bytes);
        put(h, s.budget.tokens);
        put(h, s.effects.size());
        for (const auto& e : s.effects) {
            put(h, static_cast<std::uint64_t>(e.op));
            put(h, e.target.v);
            put(h, e.payload.size);
            h.update(e.payload.digest);
            put(h, static_cast<std::uint64_t>(e.reversibility));
            put(h, static_cast<std::uint64_t>(e.argument_label.integrity));
            put(h, e.contract);
            guarded = guarded || e.expected_version != VersionPrecondition{};
        }
    }
    put(h, plan.edges.size());
    for (const auto& e : plan.edges) {
        put(h, e.before);
        put(h, e.after);
    }
    // The legacy Plan is fully delimited by the Step, effect, text and edge counts. A
    // versioned trailer preserves its unguarded encoding and keeps guard data away from
    // Step/effect boundaries. Emit both flags for each effect in canonical Plan order.
    if (guarded) {
        put(h, "AIOS.Plan.VersionPreconditions.v1");
        for (const auto& s : plan.steps) {
            for (const auto& e : s.effects) {
                const auto& guard = e.expected_version;
                const std::array flags{static_cast<std::uint8_t>(guard.required),
                                       static_cast<std::uint8_t>(guard.version.has_value())};
                h.update(flags);
                if (guard.version.has_value()) {
                    h.update(guard.version.value());
                }
            }
        }
    }
    return h.finish();
}

}  // namespace aios::core

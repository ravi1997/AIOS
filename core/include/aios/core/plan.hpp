#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "aios/core/effect.hpp"
#include "aios/core/id.hpp"

namespace aios::core {

/// "Step `before` must commit before Step `after` starts", by index into Plan::steps.
struct PlanEdge {
    std::size_t before{0};
    std::size_t after{0};

    bool operator==(const PlanEdge&) const = default;
};

/// A Goal's plan: a DAG of Step specs. Judges propose Plans; the Governor checks them whole.
struct Plan {
    GoalId goal;
    std::vector<StepSpec> steps;
    std::vector<PlanEdge> edges;
};

/// A deterministic execution order (Kahn's algorithm, lowest index first), or nullopt when
/// the Plan is malformed: an edge names a missing Step or itself, two Steps share an id, or
/// the edges form a cycle.
[[nodiscard]] std::optional<std::vector<std::size_t>> topological_order(const Plan& plan);

}  // namespace aios::core

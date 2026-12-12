#pragma once

#include <optional>
#include <vector>

#include "aios/core/budget.hpp"
#include "aios/core/id.hpp"
#include "aios/core/label.hpp"

namespace aios::core {

/// The output of a Judgment. It carries no authority and cannot be executed: only the
/// Governor can turn it into an Authorized<T>.
template <class T>
struct Proposal {
    T value;
    /// May only raise scrutiny, never skip approval.
    /// TODO(phase-zero): calibration semantics are a guess in the Phase Zero doc.
    std::optional<float> confidence;
    std::vector<ClaimId> justification;
    Label label;  ///< Join of the labels of the justification Claims.
    Budget cost;
    JudgeId judge;
};

}  // namespace aios::core

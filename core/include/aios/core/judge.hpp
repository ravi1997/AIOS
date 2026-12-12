#pragma once

#include <concepts>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "aios/core/budget.hpp"
#include "aios/core/claim.hpp"
#include "aios/core/proposal.hpp"

namespace aios::core {

/// A budgeted, capability-filtered selection of Claims materialised for one Judgment.
/// Context is pulled, not pushed: a Judgment can read only the Claims it was given.
class ContextView {
public:
    ContextView(std::vector<Claim> claims, Budget budget) : claims_(std::move(claims)), budget_(budget) {}

    [[nodiscard]] std::span<const Claim> claims() const noexcept { return claims_; }
    [[nodiscard]] const Budget& budget() const noexcept { return budget_; }

    /// Join of all labels in the view.
    [[nodiscard]] Label label() const noexcept {
        Label l = kTrusted;
        for (const auto& c : claims_) {
            l = l.join(c.label);
        }
        return l;
    }

private:
    std::vector<Claim> claims_;
    Budget budget_;
};

enum class JudgeErrorCode : std::uint8_t { OverBudget, NoAnswer, Internal };

struct JudgeError {
    JudgeErrorCode code{JudgeErrorCode::Internal};
    std::string detail;
};

/// The smallest unit of intelligence: anything that turns a view and a budget into a typed
/// Proposal. L0 rule tables and neural models implement the same interface.
template <class J>
concept Judge = requires(J& j, const ContextView& view, Budget budget) {
    typename J::output_type;
    { j.judge(view, budget) } -> std::same_as<std::expected<Proposal<typename J::output_type>, JudgeError>>;
};

}  // namespace aios::core

#pragma once

#include <expected>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "aios/core/budget.hpp"
#include "aios/core/claim.hpp"
#include "aios/core/judge.hpp"
#include "aios/core/plan.hpp"

namespace aios::planning {

/// A question for the user. Asking has no effects, so it needs no authority.
struct Question {
    std::string text;
    std::vector<core::ClaimId> about;  ///< The intent Claims the question is about.
    /// The judge whose Proposal led to the question (e.g. the intent parser, M5.31b2), so `explain`
    /// can show what the model suggested. nullopt when no model was involved.
    std::optional<core::JudgeId> suggested_by;
};

/// The judge of last resort: it always has an answer, which is to ask the user.
class AskUserJudge {
public:
    using output_type = Question;
    static constexpr core::Budget kCost{1, 0, 0};

    explicit AskUserJudge(core::JudgeId id) : id_(id) {}

    std::expected<core::Proposal<Question>, core::JudgeError> judge(const core::ContextView& view,
                                                                    core::Budget budget) const;

private:
    core::JudgeId id_;
};

/// Try `planner`; if it has no plan (no answer, over budget or an internal error), ask the user.
/// Every intent therefore ends in either a Plan for the Governor or a question for the user.
template <class Planner, class Asker>
std::variant<core::Proposal<core::Plan>, core::Proposal<Question>> plan_or_ask(Planner& planner, Asker& asker,
                                                                               const core::ContextView& view,
                                                                               core::Budget budget) {
    if (auto plan = planner.judge(view, budget)) {
        return std::move(*plan);
    }
    if (auto question = asker.judge(view, budget)) {
        return std::move(*question);
    }
    // Even the fallback could not run (no budget left): still ask, with no extra context.
    return core::Proposal<Question>{
        Question{"What would you like me to do?", {}, std::nullopt}, {}, {}, view.label(), {}, {}};
}

}  // namespace aios::planning

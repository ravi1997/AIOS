#include "aios/planning/ask_user.hpp"

#include <string>

namespace aios::planning {

std::expected<core::Proposal<Question>, core::JudgeError> AskUserJudge::judge(const core::ContextView& view,
                                                                              core::Budget budget) const {
    if (!budget.covers(kCost)) {
        return std::unexpected(core::JudgeError{core::JudgeErrorCode::OverBudget, "asking needs 1ns"});
    }
    Question q{"What would you like me to do?", {}};
    for (const auto& claim : view.claims()) {
        if (claim.predicate == "intent" && claim.status == core::EpistemicStatus::UserAsserted) {
            q.about.push_back(claim.id);
            q.text = "I have no plan for '" + claim.object + "' on object#" + std::to_string(claim.subject.v) +
                     ". How should I do it?";
        }
    }
    return core::Proposal<Question>{std::move(q), std::nullopt, {}, view.label(), kCost, id_};
}

}  // namespace aios::planning

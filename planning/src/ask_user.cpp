#include "aios/planning/ask_user.hpp"

#include <string>

namespace aios::planning {

std::expected<core::Proposal<Question>, core::JudgeError> AskUserJudge::judge(const core::ContextView& view,
                                                                              core::Budget budget) const {
    if (!budget.covers(kCost)) {
        return std::unexpected(core::JudgeError{core::JudgeErrorCode::OverBudget, "asking needs 1ns"});
    }
    Question q{"What would you like me to do?", {}, std::nullopt};
    std::string intents;
    for (const auto& claim : view.claims()) {
        if (claim.predicate == "intent" && claim.status == core::EpistemicStatus::UserAsserted) {
            q.about.push_back(claim.id);
            intents +=
                (intents.empty() ? "'" : ", '") + claim.object + "' on object#" + std::to_string(claim.subject.v);
        }
    }
    if (!intents.empty()) {
        // Every intent is named, so one the planner could not handle is never hidden.
        q.text = "I could not plan all of: " + intents + ". How should I proceed?";
    }
    auto justification = q.about;
    return core::Proposal<Question>{std::move(q), std::nullopt, std::move(justification), view.label(), kCost, id_};
}

}  // namespace aios::planning

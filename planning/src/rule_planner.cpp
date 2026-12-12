#include "aios/planning/rule_planner.hpp"

namespace aios::planning {

std::expected<core::Proposal<core::Plan>, core::JudgeError> RulePlanner::judge(const core::ContextView& view,
                                                                               core::Budget budget) const {
    if (!budget.covers(kCost)) {
        return std::unexpected(core::JudgeError{core::JudgeErrorCode::OverBudget, "rule planner needs 10ns"});
    }
    core::Proposal<core::Plan> p{core::Plan{goal_, {}, {}}, std::nullopt, {}, view.label(), kCost, id_};
    for (const auto& claim : view.claims()) {
        if (claim.predicate != "intent" || claim.status != core::EpistemicStatus::UserAsserted) {
            continue;
        }
        const PlanRule* rule = rules_.find(claim.object);
        if (rule == nullptr) {
            return std::unexpected(
                core::JudgeError{core::JudgeErrorCode::NoAnswer, "no rule for '" + claim.object + "'"});
        }
        const auto name = core::StepName::parse(rule->verb);
        if (!name) {
            return std::unexpected(
                core::JudgeError{core::JudgeErrorCode::Internal, "rule verb '" + rule->verb + "' cannot name a Step"});
        }
        for (const auto& t : rule->steps) {
            const core::StepId id{p.value.steps.size() + 1};
            p.value.steps.push_back(core::StepSpec{
                id,
                *name,
                {core::Effect{t.op, claim.subject, t.payload, core::Reversibility::Pure, claim.label, t.contract}},
                core::Budget{}});
            if (p.value.steps.size() > 1) {
                p.value.edges.push_back(core::PlanEdge{p.value.steps.size() - 2, p.value.steps.size() - 1});
            }
        }
        p.justification.push_back(claim.id);
    }
    if (p.value.steps.empty()) {
        return std::unexpected(core::JudgeError{core::JudgeErrorCode::NoAnswer, "no user intent to plan"});
    }
    return p;
}
}  // namespace aios::planning

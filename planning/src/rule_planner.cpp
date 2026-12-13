#include "aios/planning/rule_planner.hpp"

#include <optional>
#include <string>

namespace aios::planning {
namespace {

/// The one destination the intent's owner gave for `intent`, or nullptr when there is none or the
/// view names several different ones.
const core::Claim* destination_of(const core::Claim& intent, const core::ContextView& view) {
    const std::string id = std::to_string(intent.id.v);
    const core::Claim* found = nullptr;
    for (const auto& c : view.claims()) {
        if (c.predicate != "intent.destination" || c.status != core::EpistemicStatus::UserAsserted ||
            c.owner != intent.owner || c.object != id) {
            continue;
        }
        if (found != nullptr && found->subject != c.subject) {
            return nullptr;  // ambiguous: ask rather than pick one
        }
        found = &c;
    }
    return found;
}

}  // namespace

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
        bool needs_destination = false;
        for (const auto& t : rule->steps) {
            needs_destination = needs_destination || t.target == StepTemplate::Target::Destination;
        }
        const core::Claim* dest = needs_destination ? destination_of(claim, view) : nullptr;
        if (needs_destination && dest == nullptr) {
            return std::unexpected(core::JudgeError{core::JudgeErrorCode::NoAnswer,
                                                    "'" + claim.object + "' needs one destination from the user"});
        }
        for (const auto& t : rule->steps) {
            const core::StepId id{p.value.steps.size() + 1};
            const bool to_dest = t.target == StepTemplate::Target::Destination;
            const core::ObjectId target = to_dest ? dest->subject : claim.subject;
            const core::Label label = to_dest ? claim.label.join(dest->label) : claim.label;
            p.value.steps.push_back(
                core::StepSpec{id,
                               *name,
                               {core::Effect{t.op, target, t.payload, core::Reversibility::Pure, label, t.contract}},
                               core::Budget{}});
            if (p.value.steps.size() > 1) {
                p.value.edges.push_back(core::PlanEdge{p.value.steps.size() - 2, p.value.steps.size() - 1});
            }
        }
        p.justification.push_back(claim.id);
        if (dest != nullptr) {
            p.justification.push_back(dest->id);
        }
    }
    if (p.value.steps.empty()) {
        return std::unexpected(core::JudgeError{core::JudgeErrorCode::NoAnswer, "no user intent to plan"});
    }
    return p;
}
}  // namespace aios::planning

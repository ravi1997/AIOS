#pragma once

#include <expected>
#include <string>

#include "aios/core/content.hpp"
#include "aios/core/effect.hpp"
#include "aios/core/judge.hpp"

namespace aios::sim {

/// L0 judge: a fixed rule. Proposes archiving (rewriting) every object a Claim marks "stale".
/// Exists so the loop runs with no learned intelligence at all (experiment E2).
class StaleArchiverJudge {
public:
    using output_type = core::StepSpec;

    /// Puts its one replacement content into `content`, so the Writes it proposes resolve there.
    StaleArchiverJudge(core::JudgeId id, core::StepId step_id, core::ContentStore& content)
        : id_(id), step_id_(step_id), archived_(content.put("[archived]")) {}

    std::expected<core::Proposal<core::StepSpec>, core::JudgeError> judge(const core::ContextView& view,
                                                                          core::Budget budget) {
        const core::StepSpec spec{step_id_, "archive-stale", {}, core::Budget{1000, 0, 0}};
        core::Proposal<core::StepSpec> p{spec, 1.0F, {}, view.label(), core::Budget{10, 0, 0}, id_};
        if (!budget.covers(p.cost)) {
            return std::unexpected(core::JudgeError{core::JudgeErrorCode::OverBudget, "rule needs 10ns"});
        }
        for (const auto& claim : view.claims()) {
            if (claim.predicate == "status" && claim.object == "stale") {
                // A Step holds at most EffectSet::kCapacity effects; the rest stay stale until the
                // next proposal, so nothing is archived without its justification.
                if (!p.value.effects.try_push_back(core::Effect{core::Operation::Write, claim.subject, archived_,
                                                                core::Reversibility::Reversible, claim.label,
                                                                "object.write"})) {
                    break;
                }
                p.justification.push_back(claim.id);
            }
        }
        if (p.value.effects.empty()) {
            return std::unexpected(core::JudgeError{core::JudgeErrorCode::NoAnswer, "nothing stale"});
        }
        return p;
    }

private:
    core::JudgeId id_;
    core::StepId step_id_;
    core::ContentRef archived_;
};

static_assert(core::Judge<StaleArchiverJudge>);

}  // namespace aios::sim

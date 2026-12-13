#include "aios/services/consolidation.hpp"

#include <map>
#include <utility>
#include <vector>

#include "aios/core/label.hpp"
#include "aios/services/memory.hpp"

namespace aios::services {

std::expected<core::Proposal<core::Claim>, core::JudgeError> ConsolidationJudge::judge(const core::ContextView& view,
                                                                                       core::Budget budget) const {
    if (!budget.covers(cost)) {
        return std::unexpected(core::JudgeError{core::JudgeErrorCode::OverBudget, "consolidation"});
    }
    // (subject, value) -> the episodes that say it, in view order. std::map orders the keys, so
    // a strict "more episodes" comparison keeps the smallest key on ties.
    std::map<std::pair<ObjectId, std::string>, std::vector<const core::Claim*>> groups;
    for (const core::Claim& c : view.claims()) {
        if (c.predicate == episode_predicate) {
            groups[{c.subject, c.object}].push_back(&c);
        }
    }
    const std::pair<ObjectId, std::string>* best = nullptr;
    std::size_t best_n = 0;
    for (const auto& [key, episodes] : groups) {
        if (episodes.size() > best_n) {
            best = &key;
            best_n = episodes.size();
        }
    }
    if (best == nullptr || best_n < min_episodes || min_episodes == 0) {
        return std::unexpected(core::JudgeError{core::JudgeErrorCode::NoAnswer, "no repeated episodes"});
    }
    core::Claim p{};
    p.id = new_id;
    p.subject = best->first;
    p.predicate = preference_predicate;
    p.object = best->second;
    p.valid_from = now;
    p.recorded_at = now;
    p.status = core::EpistemicStatus::ModelInferred;
    std::size_t subject_total = 0;
    for (const auto& [key, episodes] : groups) {
        subject_total += key.first == best->first ? episodes.size() : 0;
    }
    const float confidence = static_cast<float>(best_n) / static_cast<float>(subject_total);
    p.confidence = confidence;
    core::Label label = core::kUntrusted;
    std::vector<core::ClaimId> cited;
    for (const core::Claim* c : groups.at(*best)) {
        cited.push_back(c->id);
        label = label.join(c->label);
        p.owner = c->owner;
    }
    p.label = label;
    p.provenance.evidence_claims = cited;
    return core::Proposal<core::Claim>{std::move(p), confidence, std::move(cited), label, cost, id};
}

core::Proposal<core::StepSpec> propose_consolidation(const core::Proposal<core::Claim>& preference,
                                                     core::ObjectId space, core::StepId step) {
    const core::Label label = preference.label.join(preference.value.label).join(core::kUntrusted);
    const core::Effect e{
        core::Operation::Create,         space, core::ContentRef::of(MemoryService::payload_for(preference.value.id)),
        core::Reversibility::Reversible, label, "memory.record"};
    return core::Proposal<core::StepSpec>{core::StepSpec{step, "memory.consolidate", {e}, core::Budget{1, 0, 0}},
                                          preference.confidence,
                                          preference.justification,
                                          label,
                                          preference.cost,
                                          preference.judge};
}

}  // namespace aios::services

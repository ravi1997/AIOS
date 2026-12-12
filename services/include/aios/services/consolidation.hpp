#pragma once

#include <cstddef>
#include <expected>
#include <string>

#include "aios/core/budget.hpp"
#include "aios/core/claim.hpp"
#include "aios/core/effect.hpp"
#include "aios/core/id.hpp"
#include "aios/core/judge.hpp"
#include "aios/core/proposal.hpp"

namespace aios::services {

/// An L0 Judge for memory consolidation (roadmap M2.19b): when one subject has the same
/// `episode_predicate` value in at least `min_episodes` episodes of the view, it proposes a
/// model-inferred `preference_predicate` Claim with that value, citing those episodes.
///
/// The proposal has no authority. It enters Memory only through `propose_consolidation` and a
/// Governor-checked memory.record, which re-checks that every cited episode is the owner's own.
/// Deterministic: the largest group wins; ties go to the smaller subject, then the smaller value.
struct ConsolidationJudge {
    using output_type = core::Claim;

    std::string episode_predicate;
    std::string preference_predicate;
    std::size_t min_episodes{3};
    core::ClaimId new_id;  ///< Id of the proposed Claim.
    core::Instant now{0};  ///< Its recorded and valid-from time.
    core::JudgeId id;
    core::Budget cost{1, 0, 0};

    [[nodiscard]] std::expected<core::Proposal<core::Claim>, core::JudgeError> judge(const core::ContextView& view,
                                                                                     core::Budget budget) const;
};

/// The Step that records a proposed preference into `space` through memory.record. The effect's
/// argument label is the proposal's label joined with untrusted: a model inference is never
/// trusted data, so the Governor sees what Memory will store.
[[nodiscard]] core::Proposal<core::StepSpec> propose_consolidation(const core::Proposal<core::Claim>& preference,
                                                                   core::ObjectId space, core::StepId step);

}  // namespace aios::services

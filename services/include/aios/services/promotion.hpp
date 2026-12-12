#pragma once

#include <cstdint>
#include <expected>

#include "aios/core/governor.hpp"
#include "aios/core/proposal.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/memory.hpp"

namespace aios::services {

/// Move one memory record into Knowledge (roadmap M2.4).
struct PromotionRequest {
    core::StepId step;
    ObjectId space;        ///< The owner's memory space; only its owner may promote.
    ClaimId memory_claim;  ///< The record to promote.
    ObjectId scope;        ///< The Knowledge scope it enters.
    ClaimId new_id;        ///< Id of the new Knowledge Claim.
};

enum class PromotionError : std::uint8_t {
    NoSuchRecord,  ///< Not in the owner's space (missing, forgotten, or only shared to the caller).
    MissingCapability,
    Rejected,  ///< Knowledge refused the promotion.
};

/// Builds the Step that promotes a memory record. The effect's argument label is the record's
/// own label (a model inference counts as tainted), read from Memory, never supplied by the
/// caller, so the Governor sees exactly what would enter Knowledge.
[[nodiscard]] std::expected<core::Proposal<core::StepSpec>, PromotionError> propose_promotion(
    const MemoryService& memory, const core::CapSet& caps, const PromotionRequest& req, core::JudgeId judge);

/// Runs an authorised promotion: re-reads the record (it may have been forgotten since the
/// Governor decided) and hands it to knowledge.promote, which re-checks the label.
std::expected<void, PromotionError> execute_promotion(const core::Authorized<core::StepSpec>& auth,
                                                      const core::CapSet& caps, const PromotionRequest& req,
                                                      const MemoryService& memory, KnowledgeService& knowledge,
                                                      Instant now);

}  // namespace aios::services

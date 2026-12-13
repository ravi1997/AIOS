#include "aios/services/promotion.hpp"

namespace aios::services {

namespace {

std::expected<Claim, PromotionError> read(const MemoryService& memory, const core::CapSet& caps,
                                          const PromotionRequest& req) {
    auto record = memory.read_own(caps, req.space, req.memory_claim);
    if (!record) {
        return std::unexpected(record.error().code == MemoryError::Code::MissingCapability
                                   ? PromotionError::MissingCapability
                                   : PromotionError::NoSuchRecord);
    }
    return *record;
}

}  // namespace

std::expected<core::Proposal<core::StepSpec>, PromotionError> propose_promotion(const MemoryService& memory,
                                                                                const core::CapSet& caps,
                                                                                const PromotionRequest& req,
                                                                                core::JudgeId judge) {
    auto record = read(memory, caps, req);
    if (!record) {
        return std::unexpected(record.error());
    }
    const bool tainted = record->label.tainted() || record->status == core::EpistemicStatus::ModelInferred;
    const core::Effect effect{core::Operation::Create,
                              req.scope,
                              core::ContentRef::of(KnowledgeService::promote_payload(req.memory_claim, req.new_id)),
                              core::Reversibility::Reversible,
                              tainted ? core::kUntrusted : core::kTrusted,
                              "knowledge.promote"};
    core::StepSpec spec{req.step, "knowledge.promote", {effect}, core::Budget{1, 0, 0}};
    return core::Proposal<core::StepSpec>{std::move(spec), std::nullopt, {req.memory_claim}, record->label, {}, judge};
}

std::expected<void, PromotionError> execute_promotion(const core::Authorized<core::StepSpec>& auth,
                                                      const core::CapSet& caps, const PromotionRequest& req,
                                                      const MemoryService& memory, KnowledgeService& knowledge,
                                                      Instant now) {
    auto record = read(memory, caps, req);
    if (!record) {
        return std::unexpected(record.error());
    }
    if (!knowledge.promote(auth, *record, req.new_id, now)) {
        return std::unexpected(PromotionError::Rejected);
    }
    return {};
}

}  // namespace aios::services

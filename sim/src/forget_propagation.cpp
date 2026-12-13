#include "aios/sim/forget_propagation.hpp"

#include <algorithm>

namespace aios::sim {

namespace {

constexpr core::Budget kRetractBudget{1'000'000, 1'000'000, 1'000'000};

}  // namespace

void ForgetPropagation::arm() {
    queue_->schedule_after(config_.period, [this] { sweep(); });
}

void ForgetPropagation::sweep() {
    ++sweeps_;
    // Drop proposals that no longer apply (someone else retracted the Claim).
    std::erase_if(pending_, [&](const Pending& p) {
        const auto live = knowledge_->promoted_from(config_.caps, p.source);
        return !std::ranges::any_of(live, [&](const services::Promotion& q) { return q.claim.id == p.target; });
    });
    for (const core::ClaimId source : knowledge_->promotion_sources(config_.caps)) {
        if (!memory_->erased(source)) {
            continue;
        }
        for (const services::Promotion& p : knowledge_->promoted_from(config_.caps, source)) {
            const bool known = declined_.contains(p.claim.id) ||
                               std::ranges::any_of(pending_, [&](const Pending& q) { return q.target == p.claim.id; });
            if (!known) {
                pending_.push_back(Pending{source, p.claim.id, p.scope, core::StepId{next_step_++}});
            }
        }
    }
    arm();
}

std::expected<void, ForgetPropagation::RetractionError> ForgetPropagation::approve(core::ClaimId target,
                                                                                   core::UserApproval approval) {
    const auto it = std::ranges::find_if(pending_, [&](const Pending& p) { return p.target == target; });
    if (it == pending_.end()) {
        return std::unexpected(RetractionError::NotPending);
    }
    const core::Effect effect{core::Operation::Write,
                              it->scope,
                              core::ContentRef::of(services::KnowledgeService::payload_for(target)),
                              core::Reversibility::Compensable,
                              core::kTrusted,
                              "knowledge.retract"};
    const core::StepSpec spec{it->step, core::StepName{"knowledge.retract"}, {effect}, core::Budget{1, 0, 0}};
    const auto auth = governor_->authorize(core::Proposal<core::StepSpec>{spec, {}, {target}, core::kTrusted, {}, {}},
                                           config_.caps, kRetractBudget, approval);
    if (!auth) {
        return std::unexpected(RetractionError::Denied);
    }
    if (!knowledge_->retract(*auth, target, next_retraction_, queue_->now())) {
        return std::unexpected(RetractionError::Refused);
    }
    next_retraction_ = core::ClaimId{next_retraction_.v + 1};
    ++retracted_;
    pending_.erase(it);
    return {};
}

bool ForgetPropagation::decline(core::ClaimId target) {
    const auto it = std::ranges::find_if(pending_, [&](const Pending& p) { return p.target == target; });
    if (it == pending_.end()) {
        return false;
    }
    declined_.insert(target);
    pending_.erase(it);
    return true;
}

}  // namespace aios::sim

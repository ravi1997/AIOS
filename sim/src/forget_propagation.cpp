#include "aios/sim/forget_propagation.hpp"

#include <algorithm>
#include <set>
#include <utility>
#include <vector>

namespace aios::sim {

namespace {

constexpr core::Budget kRetractBudget{1'000'000, 1'000'000, 1'000'000};

/// The knowledge.retract effect for `target`: Compensable, so the Governor requires the user.
core::Effect retract_effect(core::ObjectId scope, core::ClaimId target) {
    return core::Effect{core::Operation::Write,
                        scope,
                        core::ContentRef::of(services::KnowledgeService::payload_for(target)),
                        core::Reversibility::Compensable,
                        core::kTrusted,
                        "knowledge.retract"};
}

}  // namespace

void ForgetPropagation::arm() {
    queue_->schedule_after(config_.period, [this] { sweep(); });
}

void ForgetPropagation::sweep() {
    ++sweeps_;
    // Drop proposals that no longer apply (someone else retracted the Claim).
    std::erase_if(pending_, [&](const Pending& p) {
        if (knowledge_->believed(config_.caps, p.target)) {
            return false;
        }
        note(p, Outcome::Withdrawn);
        return true;
    });
    for (const core::ClaimId source : knowledge_->promotion_sources(config_.caps)) {
        if (!memory_->erased(source)) {
            continue;
        }
        for (const services::Promotion& p : knowledge_->promoted_from(config_.caps, source)) {
            propose_leaves_first(source, p.claim.id);
        }
    }
    refresh_cascades();
    arm();
}

void ForgetPropagation::propose_leaves_first(core::ClaimId source, core::ClaimId root) {
    // Iterative post-order over the readable believed dependents of `root`: every Claim is
    // proposed after all the Claims that cite it, so approving in order never hits DependentsLive.
    struct Frame {
        core::ClaimId id;
        std::vector<core::ClaimId> children;
        std::size_t next{0};
    };
    std::set<core::ClaimId> seen{root};
    const auto children_of = [&](core::ClaimId id) {
        auto deps = knowledge_->dependents(config_.caps, id);
        return deps ? std::move(*deps) : std::vector<core::ClaimId>{};
    };
    std::vector<Frame> stack;
    stack.push_back(Frame{root, children_of(root)});
    while (!stack.empty()) {
        Frame& top = stack.back();
        if (top.next < top.children.size()) {
            const core::ClaimId child = top.children[top.next++];
            if (seen.insert(child).second) {
                stack.push_back(Frame{child, children_of(child)});
            }
            continue;
        }
        const core::ClaimId id = top.id;
        stack.pop_back();
        const auto claim = knowledge_->believed(config_.caps, id);
        const bool known =
            declined_.contains(id) || std::ranges::any_of(pending_, [&](const Pending& q) { return q.target == id; });
        if (claim && !known) {
            pending_.push_back(Pending{source, id, claim->scope, core::StepId{next_step_++}});
        }
    }
}

std::expected<void, ForgetPropagation::RetractionError> ForgetPropagation::approve(core::ClaimId target,
                                                                                   core::UserApproval approval) {
    const auto it = std::ranges::find_if(pending_, [&](const Pending& p) { return p.target == target; });
    if (it == pending_.end()) {
        return std::unexpected(RetractionError::NotPending);
    }
    const core::Effect effect = retract_effect(it->scope, target);
    const core::StepSpec spec{it->step, core::StepName{"knowledge.retract"}, {effect}, core::Budget{1, 0, 0}};
    const auto auth = governor_->authorize(core::Proposal<core::StepSpec>{spec, {}, {target}, core::kTrusted, {}, {}},
                                           config_.caps, kRetractBudget, approval);
    if (!auth) {
        return std::unexpected(RetractionError::Denied);
    }
    if (!knowledge_->retract(*auth, target, next_retraction_, queue_->now(),
                             services::RetractionReason::forgotten(it->source))) {
        note(*it, Outcome::Refused);
        return std::unexpected(RetractionError::Refused);
    }
    next_retraction_ = core::ClaimId{next_retraction_.v + 1};
    ++retracted_;
    note(*it, Outcome::Approved);
    pending_.erase(it);
    refresh_cascades();
    return {};
}

std::optional<core::StepId> ForgetPropagation::cascade_step(core::ClaimId source) const {
    const auto it = cascades_.find(source);
    if (it == cascades_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::expected<void, ForgetPropagation::RetractionError> ForgetPropagation::approve_all(core::ClaimId source,
                                                                                       core::UserApproval approval) {
    const auto cascade = cascades_.find(source);
    if (cascade == cascades_.end()) {
        return std::unexpected(RetractionError::NotPending);
    }
    const core::StepId step = cascade->second;
    std::vector<Pending> batch;
    core::EffectSet effects;
    std::vector<core::ClaimId> targets;
    for (const Pending& p : pending_) {
        if (p.source == source && effects.try_push_back(retract_effect(p.scope, p.target))) {
            batch.push_back(p);
            targets.push_back(p.target);
        }
    }
    const core::StepSpec spec{step, core::StepName{"knowledge.retract"}, effects, core::Budget{1, 0, 0}};
    const auto auth =
        governor_->authorize(core::Proposal<core::StepSpec>{spec, {}, std::move(targets), core::kTrusted, {}, {}},
                             config_.caps, kRetractBudget, approval);
    if (!auth) {
        return std::unexpected(RetractionError::Denied);
    }
    cascades_.erase(cascade);  // this approval is used; what is left gets a new Step
    bool refused = false;
    for (const Pending& p : batch) {
        if (!knowledge_->retract(*auth, p.target, next_retraction_, queue_->now(),
                                 services::RetractionReason::forgotten(p.source))) {
            note(p, Outcome::Refused);
            refused = true;
            break;
        }
        next_retraction_ = core::ClaimId{next_retraction_.v + 1};
        ++retracted_;
        note(p, Outcome::Approved);
        std::erase_if(pending_, [&](const Pending& q) { return q.target == p.target; });
    }
    refresh_cascades();
    if (refused) {
        return std::unexpected(RetractionError::Refused);
    }
    return {};
}

void ForgetPropagation::refresh_cascades() {
    std::erase_if(cascades_, [&](const auto& entry) {
        return std::ranges::none_of(pending_, [&](const Pending& p) { return p.source == entry.first; });
    });
    for (const Pending& p : pending_) {
        if (!cascades_.contains(p.source)) {
            cascades_.emplace(p.source, core::StepId{next_step_++});
        }
    }
}

bool ForgetPropagation::decline(core::ClaimId target) {
    const auto it = std::ranges::find_if(pending_, [&](const Pending& p) { return p.target == target; });
    if (it == pending_.end()) {
        return false;
    }
    declined_.emplace(target, it->source);
    note(*it, Outcome::Declined);
    pending_.erase(it);
    refresh_cascades();
    return true;
}

std::vector<core::ClaimId> ForgetPropagation::declined() const {
    std::vector<core::ClaimId> out;
    out.reserve(declined_.size());
    for (const auto& [target, source] : declined_) {
        out.push_back(target);
    }
    return out;
}

bool ForgetPropagation::reconsider(core::ClaimId target) {
    const auto it = declined_.find(target);
    if (it == declined_.end()) {
        return false;
    }
    history_.push_back(HistoryEntry{it->second, target, Outcome::Reconsidered, queue_->now()});
    declined_.erase(it);
    return true;
}

}  // namespace aios::sim

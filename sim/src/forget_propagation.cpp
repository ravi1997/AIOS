#include "aios/sim/forget_propagation.hpp"

#include <algorithm>
#include <set>
#include <utility>
#include <vector>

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
    std::erase_if(pending_, [&](const Pending& p) { return !knowledge_->believed(config_.caps, p.target); });
    for (const core::ClaimId source : knowledge_->promotion_sources(config_.caps)) {
        if (!memory_->erased(source)) {
            continue;
        }
        for (const services::Promotion& p : knowledge_->promoted_from(config_.caps, source)) {
            propose_leaves_first(source, p.claim.id);
        }
    }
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

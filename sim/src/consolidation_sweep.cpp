#include "aios/sim/consolidation_sweep.hpp"

#include <algorithm>
#include <vector>

namespace aios::sim {

void ConsolidationSweep::arm() {
    queue_->schedule_after(config_.period, [this] { sweep(); });
}

bool ConsolidationSweep::already_held(const core::Claim& preference) const {
    const services::Pattern same{preference.subject, preference.predicate, preference.object};
    const auto held = memory_->recall(config_.caps, config_.space, same, queue_->now());
    if (!held) {
        return true;  // cannot tell: do not risk a duplicate
    }
    auto wanted = preference.provenance.evidence_claims;
    std::ranges::sort(wanted);
    return std::ranges::any_of(*held, [&](const core::Claim& c) {
        auto cited = c.provenance.evidence_claims;
        std::ranges::sort(cited);
        return cited == wanted;
    });
}

void ConsolidationSweep::sweep() {
    ++sweeps_;
    const core::Instant now = queue_->now();
    const core::StepId step{(sweeps_ * 2) + 1};
    services::ContextQuery query;
    query.memory_spaces = {config_.space};
    query.pattern.predicate = config_.judge.episode_predicate;
    query.now = now;
    query.budget = core::Budget{1'000'000, 1'000'000, 1'000'000};
    // TODO(roadmap M2.24): charge a real Goal budget once sweeps run under a system Goal.
    if (const auto view = context_->assemble(config_.caps, core::GoalId{0}, step, query)) {
        services::ConsolidationJudge judge = config_.judge;
        judge.now = now;
        const auto proposal = judge.judge(*context_->view(*view), query.budget);
        if (proposal && !already_held(proposal->value)) {
            const auto auth = governor_->authorize(
                services::propose_consolidation(*proposal, config_.space, core::StepId{step.v + 1}), config_.caps,
                query.budget);
            if (auth && memory_->record(*auth, proposal->value, "preference")) {
                ++recorded_;
                config_.judge.new_id = core::ClaimId{config_.judge.new_id.v + 1};
            }
        }
    }
    arm();
}

}  // namespace aios::sim

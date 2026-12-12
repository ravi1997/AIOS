#include "aios/core/governor.hpp"

#include <string>

namespace aios::core {
namespace {

std::string describe(const StepSpec& step) {
    return "step#" + std::to_string(step.id.v) + " '" + step.name + "'";
}

}  // namespace

std::expected<Authorized<StepSpec>, Denial> Governor::authorize(const Proposal<StepSpec>& proposal,
                                                                const CapSet& delegated, const Budget& available,
                                                                std::optional<UserApproval> approval) {
    const StepSpec& step = proposal.value;

    auto deny = [&](DenialReason reason, std::string detail) -> std::expected<Authorized<StepSpec>, Denial> {
        log_->append("deny " + describe(step) + ": " + detail);
        return std::unexpected(Denial{reason, std::move(detail)});
    };

    // 1. Authority: every effect must be covered by a delegated capability.
    for (const auto& effect : step.effects) {
        if (!delegated.grants(effect.target, required_rights(effect.op))) {
            return deny(DenialReason::MissingCapability, "no capability for object#" + std::to_string(effect.target.v));
        }
    }

    // 2. Budget: the Step must fit what the broker granted.
    if (!available.covers(step.budget)) {
        return deny(DenialReason::OverBudget, "budget exceeded");
    }

    // 3. Approval: keyed to reversibility and labels, never to model confidence.
    bool needs_approval = step.worst_reversibility() > policy_.auto_approve_up_to;
    if (policy_.tainted_arguments_need_approval) {
        for (const auto& effect : step.effects) {
            // A Proposal is as tainted as its evidence; an effect is as tainted as its arguments.
            if (effect.argument_label.join(proposal.label).tainted() &&
                effect.effective_reversibility() != Reversibility::Pure) {
                needs_approval = true;
            }
        }
    }
    const bool approved = approval.has_value() && approval->step == step.id;
    if (needs_approval && !approved) {
        return deny(DenialReason::NeedsApproval, "user approval required");
    }

    const AuditId audit = log_->append("allow " + describe(step) + (approved ? " (user-approved)" : ""));
    return Authorized<StepSpec>{step, delegated, audit};
}

}  // namespace aios::core

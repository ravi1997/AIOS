#include "aios/core/governor.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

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

    // 0. Contracts: every effect names a known, non-privileged service whose declared effect
    //    class matches the primitive it performs.
    std::vector<const ServiceContract*> contracts;
    contracts.reserve(step.effects.size());
    for (const auto& effect : step.effects) {
        const ServiceContract* c = contracts_->find(effect.contract);
        if (c == nullptr) {
            return deny(DenialReason::UnknownContract, "unknown contract '" + effect.contract + "'");
        }
        if (c->effect == EffectClass::Privileged) {
            return deny(DenialReason::Privileged, "privileged contract '" + c->id + "'");
        }
        if (!consistent(c->effect, effect.op)) {
            return deny(DenialReason::ContractMismatch, "effect does not match contract '" + c->id + "'");
        }
        contracts.push_back(c);
    }

    // 1. Authority: every effect must be covered by a delegated capability with the contract's rights.
    for (std::size_t i = 0; i < step.effects.size(); ++i) {
        const auto& effect = step.effects[i];
        if (!delegated.grants(effect.target, contracts[i]->required)) {
            return deny(DenialReason::MissingCapability, "no capability for object#" + std::to_string(effect.target.v));
        }
    }

    // 6. Budget: the Step's own budget plus every contract's worst-case cost must fit.
    Budget needed = step.budget;
    for (const auto* c : contracts) {
        needed = needed + c->cost_bound;
    }
    if (!available.covers(needed)) {
        return deny(DenialReason::OverBudget, "budget exceeded");
    }

    // 2-4. Approval: keyed to reversibility, external reach and taint, never to model confidence.
    bool needs_approval = false;
    for (std::size_t i = 0; i < step.effects.size(); ++i) {
        const auto& effect = step.effects[i];
        const ServiceContract& c = *contracts[i];

        // 2. The contract's floor; a Proposal may only make an effect look more dangerous.
        const Reversibility effective = worst(effect.reversibility, c.floor);

        // 3. An argument is as tainted as the data in it and the evidence behind the Proposal.
        const Label arg_label = effect.argument_label.join(proposal.label);
        for (const auto& arg : c.args) {
            if (arg_label.exceeds(arg.max_taint) || (arg.sink && arg_label.tainted())) {
                needs_approval = true;
            }
        }

        // 4. External or beyond-policy effects, unless a standing grant covers this exact call.
        const bool risky = c.effect == EffectClass::External || effective > policy_.auto_approve_up_to;
        const bool granted =
            std::ranges::any_of(policy_.standing_grants, [&](const StandingGrant& g) { return g.covers(effect); });
        if (risky && !granted) {
            needs_approval = true;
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

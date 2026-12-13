#include "aios/core/governor.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace aios::core {
namespace {

void put_u64(Sha256& h, std::uint64_t v) {
    std::array<std::uint8_t, 8> b{};
    for (std::size_t i = 0; i < b.size(); ++i) {
        b[i] = static_cast<std::uint8_t>(v >> (8U * i));
    }
    h.update(b);
}

/// Unambiguous encoding: a count, then per effect fixed-width fields and length-prefixed text,
/// so no two different EffectSets hash the same input.
Digest hash_effects(std::span<const Effect> effects) {
    Sha256 h;
    put_u64(h, effects.size());
    for (const auto& e : effects) {
        const std::array<std::uint8_t, 3> small{static_cast<std::uint8_t>(e.op),
                                                static_cast<std::uint8_t>(e.reversibility),
                                                static_cast<std::uint8_t>(e.argument_label.integrity)};
        h.update(small);
        put_u64(h, e.target.v);
        put_u64(h, e.contract.size());
        h.update(e.contract);
        h.update(e.payload.digest);
        put_u64(h, e.payload.size);
    }
    return h.finish();
}

}  // namespace

PrincipalId Governor::actor_of(const CapSet& delegated) const {
    // The actor is the domain holding the delegated authority: the user, or an agent (M8.1c).
    // Only the CapTable's record of a holder is trusted; a Cap's own holder field could be forged.
    for (const Cap& c : delegated.caps()) {
        if (const auto holder = caps_->holder_of(c)) {
            return *holder;
        }
    }
    return delegated.domain();
}

bool Governor::held(const Effect& effect, const ServiceContract& contract, const CapSet& delegated) const {
    // The contract's rights and the primitive's own, so a Delete filed under object.write
    // cannot ride on a Write capability.
    const Rights need = contract.required | primitive_rights(effect.op);
    return std::ranges::any_of(delegated.caps(), [&](const Cap& c) {
        return c.target == effect.target && includes(c.rights, need) && caps_->live(c);
    });
}

std::uint64_t Governor::next_instance() noexcept {
    static std::atomic<std::uint64_t> counter{0};
    return ++counter;
}

bool Governor::consume(const Authorized<StepSpec>& authorized) {
    if (authorized.issuer_ != instance_) {
        return false;
    }
    if (std::ranges::find(consumed_, authorized.audit()) != consumed_.end()) {
        return false;
    }
    consumed_.push_back(authorized.audit());
    return true;
}

bool Governor::revalidate(const Authorized<StepSpec>& authorized) {
    const StepSpec& step = authorized.value();
    // Fail closed at the commit boundary too: with the log exhausted, only Steps made of reads
    // may still commit (the same rule authorize() applies). The abort cannot be audited.
    if (log_->exhausted() && !std::ranges::all_of(step.effects, [&](const Effect& e) {
            const ServiceContract* c = contracts_->find(e.contract);
            return c != nullptr && c->effect == EffectClass::ReadLocal;
        })) {
        return false;
    }
    const bool ok = std::ranges::all_of(step.effects, [&](const Effect& e) {
        const ServiceContract* c = contracts_->find(e.contract);
        return c != nullptr && held(e, *c, authorized.caps());
    });
    if (ok) {
        return true;
    }
    const PrincipalId actor = authorized.actor();
    const Digest effects_digest = hash_effects(step.effects);
    auto make = [&](std::size_t i) {
        AuditRecord r;
        r.actor = actor;
        r.step = step.id;
        r.verdict = Verdict::Aborted;
        r.reason = DenialReason::MissingCapability;
        r.effects = effects_digest;
        if (i < step.effects.size()) {
            const Effect& e = step.effects[i];
            const ServiceContract* c = contracts_->find(e.contract);
            r.contract = e.contract;
            r.contract_version = c != nullptr ? c->version : SemVer{};
            r.args = e.payload.digest;
            r.args_label = e.argument_label;
            r.effective = c != nullptr ? worst(e.reversibility, c->floor) : e.reversibility;
        }
        return r;
    };
    // If the log is exhausted the abort still stands; nothing commits either way.
    [[maybe_unused]] const auto logged = log_->append_each(std::max<std::size_t>(step.effects.size(), 1), make);
    return false;
}

std::expected<AuditId, Denial> Governor::decide(GoalId goal, const Checked& step, std::span<const StepId> owners,
                                                const Label& evidence, JudgeId judge, const CapSet& delegated,
                                                const Budget& available, std::optional<PrincipalId> approver,
                                                std::optional<Denial> forced) {
    // Contracts are looked up per use rather than collected, so deciding needs no scratch
    // storage; unknown ones are null and denied below.
    auto contract = [&](std::size_t i) { return contracts_->find(step.effects[i].contract); };
    const bool reads_only = std::ranges::all_of(step.effects, [&](const Effect& e) {
        const ServiceContract* c = contracts_->find(e.contract);
        return c != nullptr && c->effect == EffectClass::ReadLocal;
    });

    // Fail closed: with no audit log, only reads may proceed.
    const bool audit_down = log_->exhausted();
    if (audit_down && !reads_only) {
        return std::unexpected(Denial{DenialReason::AuditUnavailable, "audit log exhausted"});
    }

    // A request acts for exactly one domain, so mixed holders are refused below (M8.1d).
    const PrincipalId actor = actor_of(delegated);
    const Digest effects_digest = hash_effects(step.effects);

    // Writes one record per effect (one for an empty Step) as a single atomic batch, so a
    // decision is either fully recorded or not at all. Returns the last record's id.
    auto record = [&](Verdict verdict, DenialReason reason,
                      std::optional<PrincipalId> approved_by) -> std::expected<AuditId, AuditError> {
        if (audit_down) {
            return std::unexpected(AuditError::Exhausted);
        }
        return log_->append_each(std::max<std::size_t>(step.effects.size(), 1), [&](std::size_t i) {
            AuditRecord r;
            r.actor = actor;
            r.goal = goal;
            r.step = i < owners.size() ? owners[i] : step.id;
            r.proposed_by = judge;
            r.verdict = verdict;
            r.reason = reason;
            r.approved_by = approved_by;
            r.effects = effects_digest;
            r.effective = Reversibility::Pure;
            if (i < step.effects.size()) {
                const Effect& e = step.effects[i];
                const ServiceContract* c = contract(i);
                r.contract = e.contract;
                r.contract_version = c != nullptr ? c->version : SemVer{};
                r.args = e.payload.digest;
                r.args_label = e.argument_label.join(evidence);
                r.effective = c != nullptr ? worst(e.reversibility, c->floor) : e.reversibility;
            }
            return r;
        });
    };

    auto deny = [&](DenialReason reason, const DenialDetail& detail) -> std::expected<AuditId, Denial> {
        // Every denial is logged; if even that fails the log is now exhausted, and the denial stands.
        [[maybe_unused]] const auto logged = record(Verdict::Denied, reason, std::nullopt);
        return std::unexpected(Denial{reason, detail});
    };

    if (forced) {
        return deny(forced->reason, forced->detail);
    }

    // One actor per request: an agent cannot borrow its user's capabilities, nor the reverse.
    // Holders are compared by the CapTable's record; a counterfeit has none and fails rule 1.
    if (std::ranges::any_of(delegated.caps(), [&](const Cap& c) {
            const auto holder = caps_->holder_of(c);
            return holder.has_value() && *holder != actor;
        })) {
        return deny(DenialReason::MixedHolders, "delegated capabilities are held by different domains");
    }

    // 5. Contracts: every effect names a known, non-privileged service whose declared effect
    //    class matches the primitive it performs.
    for (std::size_t i = 0; i < step.effects.size(); ++i) {
        const Effect& effect = step.effects[i];
        const ServiceContract* c = contract(i);
        if (c == nullptr) {
            return deny(DenialReason::UnknownContract,
                        DenialDetail{"unknown contract '"}.append(effect.contract).append("'"));
        }
        if (c->effect == EffectClass::Privileged) {
            return deny(DenialReason::Privileged, DenialDetail{"privileged contract '"}.append(c->id).append("'"));
        }
        if (!consistent(c->effect, effect.op)) {
            return deny(DenialReason::ContractMismatch,
                        DenialDetail{"effect does not match contract '"}.append(c->id).append("'"));
        }
    }

    // 1. Authority: every effect must be covered by a delegated capability with the contract's rights.
    for (std::size_t i = 0; i < step.effects.size(); ++i) {
        const auto& effect = step.effects[i];
        if (!held(effect, *contract(i), delegated)) {
            return deny(DenialReason::MissingCapability,
                        DenialDetail{"no capability for object#"}.append(effect.target.v));
        }
    }

    // 6. Budget: the Step's own budget plus every contract's worst-case cost must fit.
    //    Overflowing totals are refused rather than saturated, so a huge Step budget cannot
    //    hide the contracts' costs.
    std::optional<Budget> needed = step.budget;
    for (std::size_t i = 0; i < step.effects.size(); ++i) {
        needed = needed ? checked_add(*needed, contract(i)->cost_bound) : std::nullopt;
    }
    if (!needed || !available.covers(*needed)) {
        return deny(DenialReason::OverBudget, "budget exceeded");
    }

    // 2-4. Approval: keyed to reversibility, external reach and taint, never to model confidence.
    bool needs_approval = false;
    for (std::size_t i = 0; i < step.effects.size(); ++i) {
        const auto& effect = step.effects[i];
        const ServiceContract& c = *contract(i);

        // 2. The contract's floor; a Proposal may only make an effect look more dangerous.
        const Reversibility effective = worst(effect.reversibility, c.floor);

        // 3. An argument is as tainted as the data in it and the evidence behind the Proposal.
        const Label arg_label = effect.argument_label.join(evidence);
        for (const auto& arg : c.args) {
            if (arg_label.exceeds(arg.max_taint) || (arg.sink && arg_label.tainted())) {
                needs_approval = true;
            }
        }

        // 4. External or beyond-policy effects, unless a standing grant covers this exact call.
        //    Irreversible always counts, whatever the policy threshold says.
        const bool risky = c.effect == EffectClass::External || effective == Reversibility::Irreversible ||
                           effective > policy_.auto_approve_up_to;
        const bool granted =
            std::ranges::any_of(policy_.standing_grants, [&](const StandingGrant& g) { return g.covers(effect); });
        if (risky && !granted) {
            needs_approval = true;
        }
    }
    const bool approved = approver.has_value();
    if (needs_approval && !approved) {
        return deny(DenialReason::NeedsApproval, "user approval required");
    }

    const bool user_approved = needs_approval && approved;
    const auto recorded = record(user_approved ? Verdict::Approved : Verdict::Allowed, DenialReason::None,
                                 user_approved ? approver : std::nullopt);
    if (recorded) {
        return *recorded;
    }
    // The log is exhausted. Reads still pass every check above, so they proceed unaudited and
    // carry the zero AuditId; anything else fails closed.
    if (reads_only) {
        return AuditId{0};
    }
    return std::unexpected(Denial{DenialReason::AuditUnavailable, "audit log exhausted"});
}

std::expected<Authorized<StepSpec>, Denial> Governor::authorize(const Proposal<StepSpec>& proposal,
                                                                const CapSet& delegated, const Budget& available,
                                                                std::optional<UserApproval> approval) {
    const StepSpec& step = proposal.value;
    const auto approver = approval && approval->step == step.id && !approval->goal
                              ? std::optional<PrincipalId>{approval->user}
                              : std::nullopt;
    auto id = decide(GoalId{}, Checked{step.id, step.effects, step.budget}, {}, proposal.label, proposal.judge,
                     delegated, available, approver, std::nullopt);
    if (!id) {
        return std::unexpected(id.error());
    }
    return Authorized<StepSpec>{step, delegated, *id, actor_of(delegated),
                                instance_};  // a private copy; see the header
}

std::expected<Authorized<Plan>, Denial> Governor::authorize(const Proposal<Plan>& proposal, const CapSet& delegated,
                                                            const Budget& available,
                                                            std::optional<UserApproval> approval) {
    const Plan& plan = proposal.value;
    // The whole plan is checked as one Step made of every effect it could perform, so its
    // capabilities, worst reversibility and total budget are known before anything runs.
    // TODO(roadmap M1.5c2c2): check a Plan's Steps in place, without this flattened copy.
    std::vector<Effect> flat;
    std::vector<StepId> owners;
    std::optional<Budget> total = Budget{};
    for (const auto& s : plan.steps) {
        flat.insert(flat.end(), s.effects.begin(), s.effects.end());
        owners.insert(owners.end(), s.effects.size(), s.id);
        total = total ? checked_add(*total, s.budget) : std::nullopt;
    }
    // Malformed or overflowing plans are denied, and audited, like any other decision.
    std::optional<Denial> forced;
    Budget budget{};
    if (!topological_order(plan)) {
        forced = Denial{DenialReason::MalformedPlan, "plan is not a DAG of distinct steps"};
    } else if (!total) {
        forced = Denial{DenialReason::OverBudget, "plan budget overflows"};
    } else {
        budget = *total;
    }
    const auto approver =
        approval && approval->goal == plan.goal ? std::optional<PrincipalId>{approval->user} : std::nullopt;
    auto id = decide(plan.goal, Checked{StepId{}, flat, budget}, owners, proposal.label, proposal.judge, delegated,
                     available, approver, forced);
    if (!id) {
        return std::unexpected(id.error());
    }
    return Authorized<Plan>{plan, delegated, *id, actor_of(delegated), instance_};
}

}  // namespace aios::core

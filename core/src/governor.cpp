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
/// so no two different EffectSets hash the same input. `Effects` is an EffectSet or the effects
/// of a Plan read in place; both give the same digest for the same effects in the same order.
template <class Effects>
Digest hash_effects(const Effects& effects) {
    Sha256 h;
    put_u64(h, effects.size());
    for (std::size_t i = 0; i < effects.size(); ++i) {
        const Effect& e = effects[i];
        const std::array<std::uint8_t, 3> small{static_cast<std::uint8_t>(e.op),
                                                static_cast<std::uint8_t>(e.reversibility),
                                                static_cast<std::uint8_t>(e.argument_label.integrity)};
        h.update(small);
        put_u64(h, e.target.v);
        put_u64(h, e.contract.size());
        h.update(e.contract);
        h.update(e.payload.digest);
        put_u64(h, e.payload.size);
        // Preserve every pre-M3.2b digest for an unguarded Effect. A reserved marker makes a
        // guarded suffix unambiguous from the next Effect's operation byte (which is 0..5).
        if (e.expected_version.required || e.expected_version.version.has_value()) {
            const std::array<std::uint8_t, 2> precondition{
                0xFFU, static_cast<std::uint8_t>(e.expected_version.version.has_value())};
            h.update(precondition);
            if (e.expected_version.version) {
                h.update(*e.expected_version.version);
            }
        }
    }
    return h.finish();
}

}  // namespace

/// Every effect of a run of Steps, indexed as if they were one flat list, without copying any.
/// Sequential reads cost O(1): a cursor remembers the Step the last read landed in.
class Governor::Checked {
public:
    Checked(std::span<const StepSpec> steps, StepId id, Budget budget) noexcept
        : steps_(steps), id_(id), budget_(budget) {
        for (const auto& s : steps_) {
            size_ += s.effects.size();
        }
    }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] const Budget& budget() const noexcept { return budget_; }

    [[nodiscard]] const Effect& operator[](std::size_t i) const noexcept {
        seek(i);
        return steps_[step_].effects[i - base_];
    }

    /// The Step effect `i` belongs to; past the last effect (an empty Step or Plan), the given id.
    [[nodiscard]] StepId owner(std::size_t i) const noexcept {
        if (i >= size_) {
            return id_;
        }
        seek(i);
        return steps_[step_].id;
    }

private:
    void seek(std::size_t i) const noexcept {
        if (i < base_) {
            step_ = 0;
            base_ = 0;
        }
        while (i - base_ >= steps_[step_].effects.size()) {
            base_ += steps_[step_].effects.size();
            ++step_;
        }
    }

    std::span<const StepSpec> steps_;
    StepId id_;
    Budget budget_;
    std::size_t size_{0};
    mutable std::size_t step_{0};  ///< the cursor: Step of the last read...
    mutable std::size_t base_{0};  ///< ...and the flat index of its first effect
};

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

bool Governor::validate_authorization(const Authorized<StepSpec>& authorized) {
    if (authorized.issuer_ != instance_) {
        audit_abort(authorized, DenialReason::InvalidAuthorization);
        return false;
    }
    if (consumed_.contains(authorized.authorization_)) {
        audit_abort(authorized, DenialReason::InvalidAuthorization);
        return false;
    }
    return true;
}

bool Governor::consume(const Authorized<StepSpec>& authorized) {
    if (!validate_authorization(authorized)) {
        return false;
    }
    consumed_.insert(authorized.authorization_);
    return true;
}

void Governor::audit_abort(const Authorized<StepSpec>& authorized, DenialReason reason) {
    const StepSpec& step = authorized.value();
    const PrincipalId actor = authorized.actor();
    const Digest effects_digest = hash_effects(step.effects);
    auto make = [&](std::size_t i) {
        AuditRecord r;
        r.actor = actor;
        r.step = step.id;
        r.verdict = Verdict::Aborted;
        r.reason = reason;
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
    // The refusal stands if the log is exhausted; the Governor remains fail closed.
    [[maybe_unused]] const auto logged = log_->append_each(std::max<std::size_t>(step.effects.size(), 1), make);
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
    audit_abort(authorized, DenialReason::MissingCapability);
    return false;
}

std::expected<AuditId, Denial> Governor::decide(GoalId goal, const Checked& step, const Label& evidence, JudgeId judge,
                                                const CapSet& delegated, const Budget& available,
                                                std::optional<PrincipalId> approver, std::optional<Denial> forced,
                                                Mode mode) {
    // Contracts are looked up per use rather than collected, so deciding needs no scratch
    // storage; unknown ones are null and denied below.
    auto contract = [&](std::size_t i) { return contracts_->find(step[i].contract); };
    bool reads_only = true;
    for (std::size_t i = 0; i < step.size() && reads_only; ++i) {
        const ServiceContract* c = contract(i);
        reads_only = c != nullptr && c->effect == EffectClass::ReadLocal;
    }

    // Fail closed: with no audit log, only reads may proceed.
    const bool audit_down = log_->exhausted();
    if (audit_down && !reads_only) {
        return std::unexpected(Denial{DenialReason::AuditUnavailable, "audit log exhausted"});
    }

    // A request acts for exactly one domain, so mixed holders are refused below (M8.1d).
    const PrincipalId actor = actor_of(delegated);
    const Digest effects_digest = hash_effects(step);

    // Writes one record per effect (one for an empty Step) as a single atomic batch, so a
    // decision is either fully recorded or not at all. Returns the last record's id.
    auto record = [&](Verdict verdict, DenialReason reason,
                      std::optional<PrincipalId> approved_by) -> std::expected<AuditId, AuditError> {
        if (audit_down) {
            return std::unexpected(AuditError::Exhausted);
        }
        return log_->append_each(std::max<std::size_t>(step.size(), 1), [&](std::size_t i) {
            AuditRecord r;
            r.actor = actor;
            r.goal = goal;
            r.step = step.owner(i);
            r.proposed_by = judge;
            r.verdict = verdict;
            r.reason = reason;
            r.approved_by = approved_by;
            r.effects = effects_digest;
            r.effective = Reversibility::Pure;
            if (i < step.size()) {
                const Effect& e = step[i];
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

    // Records a passing decision. If the log is exhausted, reads still pass every check, so they
    // proceed unaudited and carry the zero AuditId; anything else fails closed.
    auto finish = [&](Verdict verdict, std::optional<PrincipalId> approved_by) -> std::expected<AuditId, Denial> {
        if (const auto recorded = record(verdict, DenialReason::None, approved_by)) {
            return *recorded;
        }
        if (reads_only) {
            return AuditId{0};
        }
        return std::unexpected(Denial{DenialReason::AuditUnavailable, "audit log exhausted"});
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
    for (std::size_t i = 0; i < step.size(); ++i) {
        const Effect& effect = step[i];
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
        if (!effect.expected_version.required && effect.expected_version.version.has_value()) {
            return deny(DenialReason::ContractMismatch, "version guard digest has no required guard");
        }
        const bool object_contract = effect.contract == "object.read" || effect.contract == "object.create" ||
                                     effect.contract == "object.write" || effect.contract == "object.delete";
        if (effect.expected_version.required && !object_contract) {
            return deny(DenialReason::ContractMismatch,
                        DenialDetail{"version guard unsupported by '"}.append(c->id).append("'"));
        }
    }

    // 1. Authority: every effect must be covered by a delegated capability with the contract's rights.
    for (std::size_t i = 0; i < step.size(); ++i) {
        const auto& effect = step[i];
        if (!held(effect, *contract(i), delegated)) {
            return deny(DenialReason::MissingCapability,
                        DenialDetail{"no capability for object#"}.append(effect.target.v));
        }
    }

    // 6. Budget: the Step's own budget plus every contract's worst-case cost must fit.
    //    Overflowing totals are refused rather than saturated, so a huge Step budget cannot
    //    hide the contracts' costs.
    std::optional<Budget> needed = step.budget();
    for (std::size_t i = 0; i < step.size(); ++i) {
        needed = needed ? checked_add(*needed, contract(i)->cost_bound) : std::nullopt;
    }
    if (!needed || !available.covers(*needed)) {
        return deny(DenialReason::OverBudget, "budget exceeded");
    }

    // A preflight stops here: approval is asked for when the Plan or a Step is authorised.
    if (mode == Mode::Precheck) {
        return finish(Verdict::Prechecked, std::nullopt);
    }

    // 2-4. Approval: keyed to reversibility, external reach and taint, never to model confidence.
    bool needs_approval = false;
    for (std::size_t i = 0; i < step.size(); ++i) {
        const auto& effect = step[i];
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
    return finish(user_approved ? Verdict::Approved : Verdict::Allowed, user_approved ? approver : std::nullopt);
}

std::expected<Authorized<StepSpec>, Denial> Governor::authorize(const Proposal<StepSpec>& proposal,
                                                                const CapSet& delegated, const Budget& available,
                                                                std::optional<UserApproval> approval) {
    const StepSpec& step = proposal.value;
    const auto approver = approval && approval->step == step.id && !approval->goal
                              ? std::optional<PrincipalId>{approval->user}
                              : std::nullopt;
    auto id = decide(GoalId{}, Checked{std::span{&step, 1}, step.id, step.budget}, proposal.label, proposal.judge,
                     delegated, available, approver, std::nullopt);
    if (!id) {
        return std::unexpected(id.error());
    }
    return Authorized<StepSpec>{
        step, delegated, *id, actor_of(delegated), instance_, next_authorization_++};  // a private copy; see the header
}

std::expected<AuditId, Denial> Governor::decide_plan(const Proposal<Plan>& proposal, const CapSet& delegated,
                                                     const Budget& available, std::optional<PrincipalId> approver,
                                                     Mode mode) {
    const Plan& plan = proposal.value;
    // The whole plan is checked as one Step made of every effect it could perform, read in place
    // (M1.5c2c2), so its capabilities, worst reversibility and total budget are known before
    // anything runs, and no effect is copied.
    std::optional<Budget> total = Budget{};
    for (const auto& s : plan.steps) {
        total = total ? checked_add(*total, s.budget) : std::nullopt;
    }
    // Malformed or overflowing plans are denied, and audited, like any other decision.
    std::optional<Denial> forced;
    Budget budget{};
    if (!well_formed(plan)) {
        forced = Denial{DenialReason::MalformedPlan, "plan is not a DAG of at most 64 distinct steps"};
    } else if (!total) {
        forced = Denial{DenialReason::OverBudget, "plan budget overflows"};
    } else {
        budget = *total;
    }
    return decide(plan.goal, Checked{plan.steps, StepId{}, budget}, proposal.label, proposal.judge, delegated,
                  available, approver, forced, mode);
}

std::expected<Authorized<Plan>, Denial> Governor::authorize(const Proposal<Plan>& proposal, const CapSet& delegated,
                                                            const Budget& available,
                                                            std::optional<UserApproval> approval) {
    const Plan& plan = proposal.value;
    const auto approver =
        approval && approval->goal == plan.goal ? std::optional<PrincipalId>{approval->user} : std::nullopt;
    auto id = decide_plan(proposal, delegated, available, approver, Mode::Authorize);
    if (!id) {
        return std::unexpected(id.error());
    }
    return Authorized<Plan>{plan, delegated, *id, actor_of(delegated), instance_, 0};
}

std::expected<void, Denial> Governor::check(const Proposal<Plan>& proposal, const CapSet& delegated,
                                            const Budget& available) {
    if (auto id = decide_plan(proposal, delegated, available, std::nullopt, Mode::Precheck); !id) {
        return std::unexpected(id.error());
    }
    return {};
}

}  // namespace aios::core

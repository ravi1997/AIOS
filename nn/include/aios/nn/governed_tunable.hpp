#pragma once

#include <algorithm>
#include <expected>
#include <utility>
#include <vector>

#include "aios/core/content.hpp"
#include "aios/core/effect.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/proposal.hpp"
#include "aios/nn/tunable.hpp"

/// Governed tunables (roadmap M5.8b). A GovernedTunable gives a Tunable an ObjectId and lets its
/// value change only through the ordinary Step path: a change is a Proposal<StepSpec> with one
/// Operation::Write effect on that object, contract "tunable.set", payload = a reference to the new
/// value (M1.5c2b2). The Governor authorises it against a CapTable capability (and audits the
/// decision, denials too); commit() rechecks the capability just before the write and records the
/// change Claim after it. No new Governor decision kind is needed (agreed with the core track, 2026-12-12).
namespace aios::nn {

inline constexpr const char* kTunableSetContract = "tunable.set";

template <class T>
class GovernedTunable {
public:
    /// Proposed values are put into `content` (M1.5c2b2), and commit() reads them back from it.
    GovernedTunable(Tunable<T> tunable, core::ObjectId object, core::ContentStore& content)
        : tunable_(std::move(tunable)), object_(object), content_(&content) {}
    // One wrapper per tunable: a copy would fork its value and history. Replays are refused by
    // the Governor (consume), whichever wrapper presents the authorisation.
    GovernedTunable(const GovernedTunable&) = delete;
    GovernedTunable& operator=(const GovernedTunable&) = delete;
    GovernedTunable(GovernedTunable&&) = delete;
    GovernedTunable& operator=(GovernedTunable&&) = delete;
    ~GovernedTunable() = default;

    /// Read-only: the value changes only through commit().
    [[nodiscard]] const Tunable<T>& tunable() const noexcept { return tunable_; }
    [[nodiscard]] core::ObjectId object() const noexcept { return object_; }

    /// A Proposal to set the value to `v`. It carries no authority; nothing changes until commit().
    /// Values the tunable would refuse are refused here, before they reach the Governor.
    [[nodiscard]] std::expected<core::Proposal<core::StepSpec>, TunableError> propose(T v, core::StepId step,
                                                                                      core::JudgeId judge,
                                                                                      core::Budget cost) const {
        if (auto c = tunable_.change(v, ChangeMeta{}); !c) {
            return std::unexpected(c.error());
        }
        const auto name = core::StepName::parse(std::string(kTunableSetContract) + ":" + tunable_.name());
        if (!name) {
            return std::unexpected(TunableError::NameTooLong);
        }
        core::StepSpec spec{
            step,
            *name,
            {core::Effect{core::Operation::Write, object_, content_->put(Tunable<T>::format(v)),
                          core::Reversibility::Reversible, core::kTrusted, core::ContractId{kTunableSetContract}}},
            cost};
        return core::Proposal<core::StepSpec>{std::move(spec), std::nullopt, {}, core::kTrusted, cost, judge};
    }

    /// A Proposal to restore the value the last committed change replaced.
    [[nodiscard]] std::expected<core::Proposal<core::StepSpec>, TunableError> propose_revert(core::StepId step,
                                                                                             core::JudgeId judge,
                                                                                             core::Budget cost) const {
        const auto prev = tunable_.revert_value();
        if (!prev) {
            return std::unexpected(TunableError::NothingToRevert);
        }
        return propose(*prev, step, judge, cost);
    }

    /// Commits an authorised change: exactly one tunable.set Write on this object, not committed
    /// before, whose capability is still live (Governor::revalidate, which audits an abort). The
    /// change Claim is recorded after the write and returned; its provenance is the authorised Step.
    std::expected<core::Claim, TunableError> commit(core::Governor& gov, const core::Authorized<core::StepSpec>& auth,
                                                    ChangeMeta meta) {
        const auto& step = auth.value();
        if (step.effects.size() != 1) {
            return std::unexpected(TunableError::WrongEffect);
        }
        const auto& e = step.effects.front();
        if (e.op != core::Operation::Write || e.target != object_ ||
            e.contract != core::ContractId{kTunableSetContract}) {
            return std::unexpected(TunableError::WrongEffect);
        }
        const auto text = content_->get(e.payload);
        if (!text) {
            return std::unexpected(TunableError::Malformed);  // no such value was ever proposed here
        }
        const auto v = Tunable<T>::parse(*text);
        if (!v) {
            return std::unexpected(TunableError::Malformed);
        }
        meta.step = step.id;
        meta.subject = object_;  // the Claim is about the object the authorisation covers
        auto claim = tunable_.change(*v, meta);
        if (!claim) {
            return std::unexpected(claim.error());
        }
        if (!gov.revalidate(auth)) {
            return std::unexpected(TunableError::Revoked);
        }
        // The Governor keeps the record of used authorisations, so another wrapper bound to the
        // same object cannot commit this one again.
        if (!gov.consume(auth)) {
            return std::unexpected(TunableError::Replayed);
        }
        if (auto ok = tunable_.apply(*claim); !ok) {
            return std::unexpected(ok.error());
        }
        return std::move(claim);  // moves the Claim: nothing can throw after the commit
    }

private:
    Tunable<T> tunable_;
    core::ObjectId object_;
    core::ContentStore* content_;
};

}  // namespace aios::nn

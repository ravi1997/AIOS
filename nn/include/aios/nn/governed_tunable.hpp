#pragma once

#include <algorithm>
#include <expected>
#include <utility>
#include <vector>

#include "aios/core/effect.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/proposal.hpp"
#include "aios/nn/tunable.hpp"

/// Governed tunables (roadmap M5.8b). A GovernedTunable gives a Tunable an ObjectId and lets its
/// value change only through the ordinary Step path: a change is a Proposal<StepSpec> with one
/// Operation::Write effect on that object, contract "tunable.set", payload = the new value. The
/// Governor authorises it against a CapTable capability (and audits the decision, denials too);
/// commit() rechecks the capability just before the write and records the change Claim after it.
/// No new Governor decision kind is needed (agreed with the core track, 2026-12-12).
namespace aios::nn {

inline constexpr const char* kTunableSetContract = "tunable.set";

template <class T>
class GovernedTunable {
public:
    GovernedTunable(Tunable<T> tunable, core::ObjectId object) : tunable_(std::move(tunable)), object_(object) {}
    // A copy, a move or an assignment would leave two replay records for one object (or bring
    // back an older one), letting a consumed authorisation commit twice. Construct it in place.
    // TODO(roadmap M5.9): one registry per ObjectId so two separately built instances cannot share it.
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
        core::StepSpec spec{
            step,
            std::string(kTunableSetContract) + ":" + tunable_.name(),
            {core::Effect{core::Operation::Write, object_, Tunable<T>::format(v), core::Reversibility::Reversible,
                          core::kTrusted, core::ContractId{kTunableSetContract}}},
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
        // TODO(roadmap M5.9): AuditIds are unique per log; one GovernedTunable assumes one Governor.
        if (std::ranges::find(committed_, auth.audit()) != committed_.end()) {
            return std::unexpected(TunableError::Replayed);
        }
        const auto v = Tunable<T>::parse(e.payload);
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
        Tunable<T>::grow(committed_);  // so recording the commit below cannot throw
        if (auto ok = tunable_.apply(*claim); !ok) {
            return std::unexpected(ok.error());
        }
        committed_.push_back(auth.audit());
        return *claim;
    }

private:
    Tunable<T> tunable_;
    core::ObjectId object_;
    std::vector<core::AuditId> committed_;  ///< authorisations already committed, append-only
};

}  // namespace aios::nn

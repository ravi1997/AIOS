#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <utility>

#include "aios/core/cap_table.hpp"
#include "aios/core/content.hpp"
#include "aios/core/effect.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/id.hpp"

namespace aios::services {

/// The effect payload that binds an authorization to one Claim.
[[nodiscard]] inline std::string claim_payload(core::ClaimId id) {
    return "claim:" + std::to_string(id.v);
}

/// The effect in `auth` that invokes `contract` with exactly `payload`, or nullptr.
///
/// Services accept a write only when the Governor authorised that very operation on that very
/// argument; the effect's target names the store (scope or memory space) it applies to.
[[nodiscard]] inline const core::Effect* find_effect(const core::Authorized<core::StepSpec>& auth,
                                                     std::string_view contract, std::string_view payload) {
    const auto& effects = auth.value().effects;
    const auto ref = core::ContentRef::of(payload);
    const auto* const it = std::ranges::find_if(
        effects, [&](const core::Effect& e) { return e.contract == contract && e.payload == ref; });
    return it == effects.end() ? nullptr : &*it;
}

/// The audit record the Governor wrote for `effect`, one of `auth`'s Step effects (review of
/// #653). It audits one record per effect, in order and in one batch, so the records have
/// consecutive ids ending at `auth.audit()`; `auth.audit()` alone names only the last effect's.
[[nodiscard]] inline core::AuditId effect_audit(const core::Authorized<core::StepSpec>& auth,
                                                const core::Effect& effect) noexcept {
    const auto& effects = auth.value().effects;
    const auto index = static_cast<std::size_t>(&effect - effects.begin());
    return core::AuditId{auth.audit().v - (effects.size() - 1 - index)};
}

/// True when some capability in `caps` that `table` still holds live grants `need` over `target`.
/// A Cap built from fields, or one whose ancestor was revoked, grants nothing.
[[nodiscard]] inline bool grants_live(const core::CapTable& table, const core::CapSet& caps, core::ObjectId target,
                                      core::Rights need) {
    return std::ranges::any_of(caps.caps(), [&](const core::Cap& c) {
        return c.target == target && core::includes(c.rights, need) && table.live(c);
    });
}

/// The effects of authorisations a service has already applied (roadmap M2.21).
///
/// An `Authorized` is a value that can be copied; without this a copy could commit the same
/// effect twice (for example a second retraction under a new id). Each effect is identified by
/// its authorisation's audit id and its position in the Step, so a multi-effect Step can still
/// apply each of its effects once. Services mark an effect after revalidating and before any
/// change, so a call that then fails has spent it (fail closed: ask the Governor again).
/// TODO(roadmap M1.5c): bound the set, e.g. by an epoch, like Governor::consume.
class AppliedEffects {
public:
    /// Records `e` (an effect of `auth`) as applied. False if it already was.
    bool mark(const core::Authorized<core::StepSpec>& auth, const core::Effect* e) {
        const auto index = static_cast<std::size_t>(e - auth.value().effects.data());
        return seen_.emplace(auth.audit().v, index).second;
    }

private:
    std::set<std::pair<std::uint64_t, std::size_t>> seen_;
};

}  // namespace aios::services

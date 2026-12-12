#pragma once

#include <algorithm>
#include <string>
#include <string_view>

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
    const auto it = std::ranges::find_if(
        effects, [&](const core::Effect& e) { return e.contract == contract && e.payload == payload; });
    return it == effects.end() ? nullptr : &*it;
}

}  // namespace aios::services

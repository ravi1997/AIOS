#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "aios/core/budget.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/id.hpp"
#include "aios/core/label.hpp"
#include "aios/core/reversibility.hpp"

namespace aios::core {

enum class Operation : std::uint8_t { Create, Write, Delete, Send, Export };

/// Rights an operation needs on its target.
constexpr Rights required_rights(Operation op) noexcept {
    switch (op) {
        case Operation::Create: return Rights::Create;
        case Operation::Write: return Rights::Write;
        case Operation::Delete: return Rights::Delete;
        case Operation::Send: return Rights::Send;
        case Operation::Export: return Rights::Export;
    }
    return Rights::Delegate;  // unreachable; most restrictive fallback
}

/// The least reversibility class an operation can have, whatever a Proposal declares.
/// A Proposal can only make an effect look more dangerous, never less.
/// TODO(roadmap M1): replace with ServiceContract (effect class, ArgSpec, reversibility floor,
/// required rights, cost bound, optional inverse). "Capability" means authority only.
constexpr Reversibility contract_floor(Operation op) noexcept {
    switch (op) {
        case Operation::Create:
        case Operation::Write:
        case Operation::Delete: return Reversibility::Reversible;
        case Operation::Send:
        case Operation::Export: return Reversibility::Irreversible;
    }
    return Reversibility::Irreversible;
}

/// One effect a Step wants, described as data. Steps never perform effects directly.
struct Effect {
    Operation op{Operation::Write};
    ObjectId target;
    std::string payload;
    Reversibility reversibility{Reversibility::Reversible};  ///< From the service contract.
    Label argument_label;                                    ///< Taint of the data flowing into this effect.

    /// Class the Governor uses: the declared class, raised to the contract floor.
    [[nodiscard]] constexpr Reversibility effective_reversibility() const noexcept {
        return worst(reversibility, contract_floor(op));
    }
};

using EffectSet = std::vector<Effect>;

/// What a Plan asks to run: a named, bounded activation and the effects it would commit.
struct StepSpec {
    StepId id;
    std::string name;
    EffectSet effects;
    Budget budget;

    [[nodiscard]] Reversibility worst_reversibility() const noexcept {
        Reversibility r = Reversibility::Pure;
        for (const auto& e : effects) {
            r = worst(r, e.effective_reversibility());
        }
        return r;
    }
};

}  // namespace aios::core

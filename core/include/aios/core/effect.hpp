#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "aios/core/budget.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/id.hpp"
#include "aios/core/label.hpp"
#include "aios/core/reversibility.hpp"
#include "aios/core/service_contract.hpp"

namespace aios::core {

enum class Operation : std::uint8_t { Read, Create, Write, Delete, Send, Export };

/// Whether a simulator primitive matches what its contract declares.
constexpr bool consistent(EffectClass effect, Operation op) noexcept {
    switch (op) {
        case Operation::Read: return effect == EffectClass::ReadLocal;
        case Operation::Create:
        case Operation::Write:
        case Operation::Delete: return effect == EffectClass::WriteLocal;
        case Operation::Send:
        case Operation::Export: return effect == EffectClass::External;
    }
    return false;
}

/// Rights the primitive itself needs, whatever contract it is filed under. The Governor
/// requires these as well as the contract's, so a Delete labelled "object.write" cannot ride
/// on a Write capability.
constexpr Rights primitive_rights(Operation op) noexcept {
    switch (op) {
        case Operation::Read: return Rights::Read;
        case Operation::Create: return Rights::Create;
        case Operation::Write: return Rights::Write;
        case Operation::Delete: return Rights::Delete;
        case Operation::Send: return Rights::Send;
        case Operation::Export: return Rights::Export;
    }
    return Rights::Delegate;  // unreachable; never granted implicitly
}

/// One effect a Step wants, described as data. Steps never perform effects directly.
struct Effect {
    Operation op{Operation::Write};
    ObjectId target;
    std::string payload;
    /// As declared by the Proposal. The Governor raises it to the contract's floor.
    Reversibility reversibility{Reversibility::Reversible};
    Label argument_label;  ///< Taint of the data flowing into this effect.
    ContractId contract;   ///< The service operation invoked, e.g. "mail.send".
};

using EffectSet = std::vector<Effect>;

/// What a Plan asks to run: a named, bounded activation and the effects it would commit.
struct StepSpec {
    StepId id;
    std::string name;
    EffectSet effects;
    Budget budget;
};

}  // namespace aios::core

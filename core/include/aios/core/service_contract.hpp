#pragma once

#include <compare>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "aios/core/budget.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/label.hpp"
#include "aios/core/reversibility.hpp"

namespace aios::core {

/// What kind of change invoking a service makes. Taken from the contract, never from a model.
enum class EffectClass : std::uint8_t {
    ReadLocal,     ///< Reads objects or claims; no state change.
    WriteLocal,    ///< Changes local objects or claims.
    ControlLocal,  ///< Changes scheduling, budgets, agent lifecycle.
    External,      ///< Data or signals leave the machine (send, export, network).
    Privileged,    ///< Policy store, capability minting: never invocable by agents.
};

/// One argument of a service operation.
/// TODO(roadmap M3.6): typed arguments (TypeId) arrive with the binary schema encoding.
struct ArgSpec {
    std::string name;
    bool sink{false};           ///< The value reaches an External effect (recipient, URL, payload).
    Label max_taint{kTrusted};  ///< Most tainted label accepted without approval.
};

struct SemVer {
    std::uint16_t major{0};
    std::uint16_t minor{0};
    std::uint16_t patch{0};

    constexpr auto operator<=>(const SemVer&) const = default;
};

/// Stable, dotted name of an operation, e.g. "mail.send".
using ContractId = std::string;

/// A typed description of what a service operation does: its effects, how reversible they are,
/// the rights a capability must carry to invoke it, and what it may cost.
///
/// "Capability" means authority only; a ServiceContract grants nothing by itself.
struct ServiceContract {
    ContractId id;
    SemVer version;
    std::vector<ArgSpec> args;
    EffectClass effect{EffectClass::Privileged};
    Reversibility floor{Reversibility::Irreversible};  ///< Minimum class; a Proposal may only raise it.
    Rights required{Rights::None};                     ///< Rights a Cap must carry to invoke.
    Budget cost_bound;                                 ///< Worst-case resources for one call.
    std::optional<ContractId> inverse;                 ///< Undo or compensating operation.
};

/// Contract for an external tool nobody has reviewed yet (e.g. one reached through MCP):
/// External, Irreversible, every argument a sink, until a person signs a narrower contract.
ServiceContract external_tool_contract(ContractId id, const std::vector<std::string>& arg_names, Rights required);

/// The set of contracts the Governor knows. Unknown operations are denied.
/// TODO(roadmap M1.7): contracts are added only through a user-signed change.
class ContractRegistry {
public:
    /// Returns false (and changes nothing) if a contract with the same id exists.
    bool add(ServiceContract contract);

    [[nodiscard]] const ServiceContract* find(std::string_view id) const;
    [[nodiscard]] std::size_t size() const noexcept { return contracts_.size(); }

    /// The simulator's built-in services: object.create, object.write, object.delete,
    /// mail.send, data.export.
    [[nodiscard]] static ContractRegistry builtin();

private:
    std::map<ContractId, ServiceContract, std::less<>> contracts_;
};

}  // namespace aios::core

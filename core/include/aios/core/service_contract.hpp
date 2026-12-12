#pragma once

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iosfwd>
#include <map>
#include <optional>
#include <stdexcept>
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

enum class ContractIdError : std::uint8_t { Empty, TooLong };

/// Stable, dotted name of an operation, e.g. "mail.send", stored inline so that Effects and
/// audit records carry it without touching the heap.
///
/// A name that does not fit is refused, never truncated: two operations must never share an id.
/// Use `parse` for names from outside (an MCP tool list); the constructors are for names written
/// in code, where an over-long literal fails to compile and a runtime one throws.
class ContractId {
public:
    static constexpr std::size_t kMaxSize = 63;

    constexpr ContractId() = default;
    // Implicit, so a literal reads naturally where a ContractId is expected.
    constexpr ContractId(const char* s) : ContractId(std::string_view{s}) {}  // NOLINT(google-explicit-constructor)
    constexpr explicit ContractId(std::string_view s) {
        if (s.size() > kMaxSize) {
            throw std::length_error("ContractId longer than ContractId::kMaxSize");
        }
        for (const char c : s) {
            buf_[size_++] = c;
        }
    }

    [[nodiscard]] static constexpr std::expected<ContractId, ContractIdError> parse(std::string_view s) noexcept {
        if (s.empty()) {
            return std::unexpected(ContractIdError::Empty);
        }
        if (s.size() > kMaxSize) {
            return std::unexpected(ContractIdError::TooLong);
        }
        return ContractId{s};
    }

    [[nodiscard]] constexpr std::string_view view() const noexcept { return {buf_.data(), size_}; }
    // Implicit, like std::string's, so lookups and hashing take an id where they take text.
    constexpr operator std::string_view() const noexcept { return view(); }  // NOLINT(google-explicit-constructor)
    [[nodiscard]] std::string str() const { return std::string{view()}; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }

    friend constexpr bool operator==(const ContractId& a, const ContractId& b) noexcept { return a.view() == b.view(); }
    friend constexpr bool operator==(const ContractId& a, std::string_view b) noexcept { return a.view() == b; }
    friend constexpr bool operator==(const ContractId& a, const char* b) noexcept { return a.view() == b; }
    friend constexpr std::strong_ordering operator<=>(const ContractId& a, const ContractId& b) noexcept {
        return a.view() <=> b.view();
    }
    friend constexpr std::strong_ordering operator<=>(const ContractId& a, std::string_view b) noexcept {
        return a.view() <=> b;
    }

private:
    std::array<char, kMaxSize> buf_{};
    std::uint8_t size_{0};
};

/// Display helpers. They allocate; use them only outside the Governor's decision path.
[[nodiscard]] std::string operator+(std::string_view lhs, const ContractId& rhs);
[[nodiscard]] std::string operator+(const ContractId& lhs, std::string_view rhs);
std::ostream& operator<<(std::ostream& os, const ContractId& id);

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

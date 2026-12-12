#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <utility>

#include "aios/core/audit.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/effect.hpp"
#include "aios/core/proposal.hpp"
#include "aios/core/service_contract.hpp"

namespace aios::core {

class Governor;

/// A Proposal the Governor approved, bound to the capabilities that justify it.
/// Only the Governor can construct one; a Proposal never converts into it.
template <class T>
class Authorized {
public:
    [[nodiscard]] const T& value() const noexcept { return value_; }
    [[nodiscard]] const CapSet& caps() const noexcept { return caps_; }
    [[nodiscard]] AuditId audit() const noexcept { return audit_; }

private:
    friend class Governor;
    Authorized(T value, CapSet caps, AuditId audit) : value_(std::move(value)), caps_(std::move(caps)), audit_(audit) {}

    T value_;
    CapSet caps_;
    AuditId audit_;
};

/// User-signed rules the Governor applies. Agents may draft one only as a Proposal.
/// TODO(open-question-3): precedence between kernel integrity, audit and user control.
struct Policy {
    /// Effects up to this class run without asking the user.
    Reversibility auto_approve_up_to{Reversibility::Reversible};
    /// Any effect whose arguments are tainted needs approval regardless of class.
    bool tainted_arguments_need_approval{true};
};

/// An explicit user approval for one specific Step.
/// TODO(phase-zero): must become a signed token from a user principal.
struct UserApproval {
    StepId step;
    PrincipalId user;
};

enum class DenialReason : std::uint8_t {
    UnknownContract,
    ContractMismatch,
    Privileged,
    MissingCapability,
    OverBudget,
    NeedsApproval,
};

struct Denial {
    DenialReason reason{DenialReason::MissingCapability};
    std::string detail;
};

/// The single gate between proposing and acting.
///
/// Authority enters only through `delegated` (from a user), never through the Proposal.
class Governor {
public:
    Governor(Policy policy, const ContractRegistry& contracts, AuditLog& log)
        : policy_(policy), contracts_(&contracts), log_(&log) {}

    [[nodiscard]] std::expected<Authorized<StepSpec>, Denial> authorize(
        const Proposal<StepSpec>& proposal, const CapSet& delegated, const Budget& available,
        std::optional<UserApproval> approval = std::nullopt);

private:
    Policy policy_;
    const ContractRegistry* contracts_;
    AuditLog* log_;
};

}  // namespace aios::core

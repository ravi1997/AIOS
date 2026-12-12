#pragma once

#include <algorithm>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <utility>
#include <vector>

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

/// A user's standing permission for one contract over an exact set of argument values,
/// e.g. "mail.send to alice@example" without asking each time. It waives the approval that
/// External and Irreversible effects need (rule 4), never the approval taint needs (rule 3).
/// TODO(roadmap M1.7): grants must be signed by a user principal.
struct StandingGrant {
    ContractId contract;
    std::vector<std::string> payloads;  ///< Exact argument values covered; empty covers none.

    [[nodiscard]] bool covers(const Effect& e) const {
        return e.contract == contract && std::ranges::find(payloads, e.payload) != payloads.end();
    }
};

/// User-signed rules the Governor applies. Agents may draft one only as a Proposal.
/// Principle order (decided 2026-12-12): kernel integrity, then audit integrity, then user control.
struct Policy {
    /// Local effects up to this class run without asking the user.
    Reversibility auto_approve_up_to{Reversibility::Reversible};
    std::vector<StandingGrant> standing_grants;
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
/// Rules, in order (design doc interface specs v0.2): contract known and not privileged (5);
/// capability with the contract's rights (1); cost bounds fit the budget (6); effective
/// reversibility is the stricter of floor and declaration (2); tainted sink arguments need
/// approval (3); External and Irreversible effects need approval unless a standing grant
/// covers them (4). Every decision is audited.
class Governor {
public:
    Governor(Policy policy, const ContractRegistry& contracts, AuditLog& log)
        : policy_(std::move(policy)), contracts_(&contracts), log_(&log) {}

    [[nodiscard]] std::expected<Authorized<StepSpec>, Denial> authorize(
        const Proposal<StepSpec>& proposal, const CapSet& delegated, const Budget& available,
        std::optional<UserApproval> approval = std::nullopt);

private:
    Policy policy_;
    const ContractRegistry* contracts_;
    AuditLog* log_;
};

}  // namespace aios::core

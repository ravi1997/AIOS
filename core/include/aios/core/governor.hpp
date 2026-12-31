#pragma once

#include <algorithm>
#include <cstdint>
#include <expected>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "aios/core/audit.hpp"
#include "aios/core/cap_table.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/effect.hpp"
#include "aios/core/fixed_text.hpp"
#include "aios/core/plan.hpp"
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
    /// The domain the Governor attributed the decision to, fixed at authorisation so later
    /// aborts are audited under it even after the capabilities' slots are reused (M1.8).
    [[nodiscard]] PrincipalId actor() const noexcept { return actor_; }

private:
    friend class Governor;
    Authorized(T value, const CapSet& caps, AuditId audit, PrincipalId actor, std::uint64_t issuer,
               std::uint64_t authorization)
        : value_(std::move(value)),
          caps_(caps),
          audit_(audit),
          actor_(actor),
          issuer_(issuer),
          authorization_(authorization) {}

    T value_;
    CapSet caps_;
    AuditId audit_;
    PrincipalId actor_;
    std::uint64_t issuer_;         ///< the minting Governor's instance id; only it can consume this
    std::uint64_t authorization_;  ///< unique within the issuer, even when no audit record exists
};

/// A user's standing permission for one contract over an exact set of argument values,
/// e.g. "mail.send to alice@example" without asking each time. It waives the approval that
/// External and Irreversible effects need (rule 4), never the approval taint needs (rule 3).
/// TODO(roadmap M1.7): grants must be signed by a user principal.
struct StandingGrant {
    ContractId contract;
    std::vector<ContentRef> payloads;  ///< Exact arguments covered, by reference; empty covers none.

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
    /// Set to approve a whole Plan for this Goal instead of one Step.
    std::optional<GoalId> goal{};  // NOLINT(readability-redundant-member-init): keeps {step, user} warning-free
};

/// Why a decision went against the request, for people. `reason` is the data; `detail` is a
/// bounded explanation held inline, so denying never allocates.
using DenialDetail = FixedText<96>;

struct Denial {
    DenialReason reason{DenialReason::MissingCapability};
    DenialDetail detail;
};

/// The single gate between proposing and acting.
///
/// Authority enters only through `delegated` (from a user), never through the Proposal, and
/// only capabilities that are live in the CapTable (minted there, chain unrevoked) count.
/// Rules, in order (design doc interface specs v0.2): contract known and not privileged (5);
/// capability with the contract's rights (1); cost bounds fit the budget (6); effective
/// reversibility is the stricter of floor and declaration (2); tainted sink arguments need
/// approval (3); External and Irreversible effects need approval unless a standing grant
/// covers them (4). Every decision is audited, one AuditRecord per effect.
/// If the audit log is exhausted, the Governor fails closed: it denies everything except
/// Steps made only of ReadLocal effects.
/// Authorising a Plan reads its Steps' effects in place (M1.5c2c2) and checks its shape without the
/// heap (M1.5c2c3), so the only allocation is the private copy in `Authorized<Plan>`.
class Governor {
public:
    Governor(Policy policy, const ContractRegistry& contracts, const CapTable& caps, AuditLog& log)
        : policy_(std::move(policy)), contracts_(&contracts), caps_(&caps), log_(&log), instance_(next_instance()) {}
    // One Governor per audit log: a copy would carry its own record of consumed authorisations.
    Governor(const Governor&) = delete;
    Governor& operator=(const Governor&) = delete;
    Governor(Governor&&) = delete;
    Governor& operator=(Governor&&) = delete;
    ~Governor() = default;

    /// The approved Step is copied into `Authorized`, never moved: a moved vector would keep
    /// the proposer's references to its effects alive, letting it swap a payload after approval.
    /// That copy is the only allocation on this path when the audit log has room reserved.
    [[nodiscard]] std::expected<Authorized<StepSpec>, Denial> authorize(
        const Proposal<StepSpec>& proposal, const CapSet& delegated, const Budget& available,
        std::optional<UserApproval> approval = std::nullopt);

    /// Static check of a whole Plan before any Step runs: the same rules over every effect it
    /// could perform, with the sum of its Steps' budgets. A malformed Plan (cycle, unknown
    /// Step index, duplicate Step id, more than kMaxPlanSteps Steps) is denied. Each Step is still authorised on its
    /// own when it runs, so a plan-level authorisation is necessary, never sufficient.
    [[nodiscard]] std::expected<Authorized<Plan>, Denial> authorize(
        const Proposal<Plan>& proposal, const CapSet& delegated, const Budget& available,
        std::optional<UserApproval> approval = std::nullopt);

    /// Preflight of a whole Plan (M1.9): well-formedness, contracts (5), capabilities (1) and the
    /// summed budget (6), through the same path as authorize(), without the approval rules (2-4).
    /// A pass is audited as Prechecked, one record per effect, and denials as usual. It returns
    /// nothing executable: the Plan and every Step must still be authorised before they run.
    [[nodiscard]] std::expected<void, Denial> check(const Proposal<Plan>& proposal, const CapSet& delegated,
                                                    const Budget& available);

    /// Rechecks rule 1 just before an authorised Step commits: every effect must still be
    /// covered by a live capability, so revoking one after authorisation stops the commit.
    /// A failed recheck is a decision, audited as Aborted. Returns true when the Step may commit.
    /// Once the audit log is exhausted only Steps made of reads may commit (fail closed).
    [[nodiscard]] bool revalidate(const Authorized<StepSpec>& authorized);

    /// True once the audit log this Governor writes to is exhausted (every write then fails
    /// closed). Read-only, so services can report why a revalidation failed (roadmap M2.22).
    [[nodiscard]] bool audit_exhausted() const noexcept { return log_->exhausted(); }

    /// Read-only contract metadata for deterministic executors and receipt construction.
    [[nodiscard]] const ServiceContract* contract(std::string_view id) const { return contracts_->find(id); }

    /// Checks that an authorised Step came from this Governor and has not committed. A refusal
    /// is audited but a successful check does not spend the token; Executor calls this before
    /// content validation and staging, then consume() at the commit boundary.
    [[nodiscard]] bool validate_authorization(const Authorized<StepSpec>& authorized);

    /// Marks an authorised Step as used. Returns false and audits an abort if it was already
    /// consumed, or if another Governor minted it (even one sharing this audit log), so one
    /// authorisation commits at most once whichever component holds it. Call it after all
    /// fallible staging and immediately before the first change; it may throw std::bad_alloc,
    /// changing nothing. An exhausted audit log cannot record the refusal; it still refuses.
    /// The seen-set grows by one issuer-local id per committed authorisation. It is not on the
    /// allocation-free authorize/deny/revalidate path. TODO(roadmap M1.5c): bound it, e.g. by an epoch.
    [[nodiscard]] bool consume(const Authorized<StepSpec>& authorized);

private:
    [[nodiscard]] PrincipalId actor_of(const CapSet& delegated) const;
    /// The effects decide() checks, read in place: one Step's, or every Step of a Plan in order.
    class Checked;
    /// Authorize runs every rule; Precheck stops before the approval rules and audits a pass as Prechecked.
    enum class Mode : std::uint8_t { Authorize, Precheck };
    /// Well-formedness and the summed budget of `plan`, then decide() over every effect it could perform.
    std::expected<AuditId, Denial> decide_plan(const Proposal<Plan>& proposal, const CapSet& delegated,
                                               const Budget& available, std::optional<PrincipalId> approver, Mode mode);
    /// Rules 5, 1, 6, 2-4 over `step`'s effects, audited under `goal` (zero for a direct Step), each record naming
    /// the Step its effect belongs to. `approver` is the user whose approval matched this decision. A `forced`
    /// denial skips the rules but is still audited. Allocates nothing when the log has room reserved.
    std::expected<AuditId, Denial> decide(GoalId goal, const Checked& step, const Label& evidence, JudgeId judge,
                                          const CapSet& delegated, const Budget& available,
                                          std::optional<PrincipalId> approver, std::optional<Denial> forced,
                                          Mode mode = Mode::Authorize);
    [[nodiscard]] bool held(const Effect& effect, const ServiceContract& contract, const CapSet& delegated) const;
    void audit_abort(const Authorized<StepSpec>& authorized, DenialReason reason);

    Policy policy_;
    const ContractRegistry* contracts_;
    const CapTable* caps_;
    AuditLog* log_;
    [[nodiscard]] static std::uint64_t next_instance() noexcept;

    std::uint64_t instance_;
    std::uint64_t next_authorization_{1};
    std::set<std::uint64_t> consumed_;  ///< issuer-local ids already committed, append-only
};

}  // namespace aios::core

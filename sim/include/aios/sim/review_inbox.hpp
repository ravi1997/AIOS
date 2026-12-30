#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <vector>

#include "aios/core/capability.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/id.hpp"
#include "aios/core/plan.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/retention_review.hpp"
#include "aios/sim/scope_review.hpp"
#include "aios/sim/share_review.hpp"

namespace aios::sim {

/// One list of what the review sweeps suggest (roadmap M2.96), for the user to go through in one
/// place: idle grants (ShareReviewSweep), unused Knowledge scopes (ScopeReview) and Memory records
/// their owner stopped using (RetentionReview). It holds no suggestions of its own: it reads the
/// reviews each time and routes dismiss and reconsider back to the review that made the item.
/// Any review may be absent. The reviews must outlive the inbox.
class ReviewInbox {
public:
    struct Item {
        enum class Kind : std::uint8_t { Share, Scope, Retention };
        Kind kind{Kind::Share};
        core::ObjectId target;                                 ///< The space (Share, Retention) or scope (Scope).
        std::optional<core::PrincipalId> with = std::nullopt;  ///< Share: the idle grantee.
        std::optional<core::ClaimId> record = std::nullopt;    ///< Retention: the unused record.
        core::Instant since{0};                                ///< Unused since.
        /// Share: the grant decisions it is idle under (IdleGrant::grants, M2.88a).
        std::vector<core::AuditId>
            grants{};  // NOLINT(readability-redundant-member-init): keeps 5-field inits warning-free

        friend bool operator==(const Item&, const Item&) = default;
    };

    ReviewInbox(ShareReviewSweep* shares, ScopeReview* scopes, RetentionReview* retention)
        : shares_{shares}, scopes_{scopes}, retention_{retention} {}

    /// Every pending suggestion, unused longest first (by `since`, then kind, then ids).
    [[nodiscard]] std::vector<Item> items() const;
    /// Every dismissal still in force, in the same order.
    [[nodiscard]] std::vector<Item> dismissed() const;
    /// Dismisses `item` in its review. False if that review is absent or does not have exactly
    /// this item pending (same kind, ids and `since`), e.g. it lapsed and was suggested anew.
    bool dismiss(const Item& item);
    /// Dismisses `item` until `until` (M2.110): like `dismiss`, but at the first sweep at or after
    /// `until` the dismissal lapses and the item is suggested again if still unused. Same
    /// refusals as `dismiss`.
    bool snooze(const Item& item, core::Instant until);
    /// When the dismissal of `item` ends, if it was snoozed; nullopt if kept for good or not dismissed.
    [[nodiscard]] std::optional<core::Instant> snoozed_until(const Item& item) const;
    /// Takes back the dismissal of `item` in its review. False if exactly this item is not
    /// dismissed there.
    bool reconsider(const Item& item);

    /// Why `propose` made no Plan.
    struct ProposeError {
        enum class Code : std::uint8_t {
            NotPending,  ///< Exactly this item is not pending now (or its review is absent).
            Memory,      ///< Memory refused to plan it; see `memory`.
            Knowledge,   ///< Knowledge refused to plan it; see `knowledge`.
            Denied,      ///< The Governor's precheck denied the Plan (M2.114); see `denial`.
        };
        Code code{Code::NotPending};
        std::optional<services::MemoryError> memory = std::nullopt;
        std::optional<services::KnowledgeError> knowledge = std::nullopt;
        std::optional<core::Denial> denial = std::nullopt;
    };
    /// Who would run a proposal, for `propose`'s precheck (M2.114): the Governor, the
    /// capabilities the Steps would run with and the budget available to the whole Plan.
    struct Precheck {
        core::Governor* governor = nullptr;  ///< Null refuses every proposal (Denied, no denial).
        core::CapSet caps;
        core::Budget available;
    };
    /// The Plan for `goal` (Step ids from `first`) that acts on a pending `item` (M2.103): for
    /// Share, `unshare_all_plan` of the grantee; for Scope, `close_tree_plan` of the scope; for
    /// Retention, one memory.forget Step (forgetting also erases the records citing it, see
    /// RetentionReview::takes). It first sweeps the item's review at `now`, so use since the last
    /// sweep counts and nothing the user kept is taken along (review of #673), and it is planned
    /// with the reading capabilities of that review. It only proposes: the Governor authorises
    /// each Step, and forgetting, closing and retracting need the user's approval there. Refused
    /// with NotPending unless exactly this item is still pending after that sweep, so a decision
    /// made on a stale listing acts on nothing; a caller acting later must propose again.
    [[nodiscard]] std::expected<core::Plan, ProposeError> propose(const Item& item, core::GoalId goal,
                                                                  core::StepId first, core::Instant now);
    /// `propose`, then the Governor's preflight of the whole Plan (Governor::check: shape,
    /// contracts, capabilities, total cost; audited as Prechecked) with `precheck`'s capabilities
    /// and budget (M2.114). Refused with Denied, carrying the Governor's Denial, when the user
    /// could not run it anyway, so nobody is asked to approve a Plan bound to fail. A pass returns
    /// the same Plan, still nothing executable: each Step is authorised, with its approvals, as it
    /// runs.
    [[nodiscard]] std::expected<core::Plan, ProposeError> propose(const Item& item, core::GoalId goal,
                                                                  core::StepId first, core::Instant now,
                                                                  const Precheck& precheck);

private:
    [[nodiscard]] std::vector<Item> collect(bool pending) const;

    ShareReviewSweep* shares_;
    ScopeReview* scopes_;
    RetentionReview* retention_;
};

}  // namespace aios::sim

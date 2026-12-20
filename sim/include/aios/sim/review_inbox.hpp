#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "aios/core/id.hpp"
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
    /// Takes back the dismissal of `item` in its review. False if exactly this item is not
    /// dismissed there.
    bool reconsider(const Item& item);

private:
    [[nodiscard]] std::vector<Item> collect(bool pending) const;

    ShareReviewSweep* shares_;
    ScopeReview* scopes_;
    RetentionReview* retention_;
};

}  // namespace aios::sim

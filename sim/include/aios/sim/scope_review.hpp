#pragma once

#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "aios/core/capability.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/sim/event_queue.hpp"
#include "aios/sim/review.hpp"

namespace aios::sim {

/// One unused scope, unused since `since` (ScopeReview::Idle).
struct IdleScope {
    core::ObjectId scope;
    core::Instant since{0};

    friend bool operator==(const IdleScope&, const IdleScope&) = default;
    /// Oldest first, then scope id (review of #661): the documented order of pending() and dismissed().
    friend auto order_key(const IdleScope& i) noexcept { return std::tuple{i.since, i.scope.v}; }
    friend auto operator<=>(const IdleScope&, const IdleScope&) = default;
};

/// Finds Knowledge scopes nobody uses (roadmap M2.91): every `period` it looks at each scope
/// `caps` can read (list_scopes) and suggests those with no assert and no read for `idle`
/// (scope_activity). It only suggests; closing a scope stays `close_tree_plan` run through
/// CloseTreeRunner, one approved Step at a time.
///
/// A scope is unused since the latest assert or read anywhere in its subtree (the scopes under it
/// that `caps` can read, M2.99), whichever is later; reads count only when Knowledge has a read
/// clock. A whole unused subtree is suggested once, by its root, and dismissing that root keeps the
/// whole subtree; a scope is suggested on its own only while its parent's tree is in use. A scope
/// never written nor read has nothing to measure from and is not suggested. Scheduling, dismissal
/// and saved state are Review's: using the scope drops its suggestion or dismissal at the next
/// sweep.
class ScopeReview : public Review<ScopeReview, IdleScope> {
public:
    using Idle = IdleScope;

    /// Throws std::invalid_argument when `period` is 0.
    ScopeReview(EventQueue& queue, const services::KnowledgeService& knowledge, const core::CapSet& caps,
                core::Instant idle, core::Instant period)
        : Review{queue, idle, period}, knowledge_{&knowledge}, caps_{caps} {}

    /// Reviews every scope `caps` can read at `now`, updating `pending()` and `dismissed()`.
    void sweep(core::Instant now);
    /// The user keeps the scope: drops the suggestion and remembers it. False if not pending.
    bool dismiss(core::ObjectId scope);
    /// Takes back a dismissal: the next sweep suggests the scope again if it is still unused.
    /// False if not dismissed.
    bool reconsider(core::ObjectId scope);

    /// Since when a scope with `activity` counts as unused; nullopt if it was never written or read.
    [[nodiscard]] static std::optional<core::Instant> unused_since(const services::ScopeActivity& activity);

    /// The service this review reads and the capabilities it reads with (M2.103).
    [[nodiscard]] const services::KnowledgeService& knowledge() const noexcept { return *knowledge_; }
    [[nodiscard]] const core::CapSet& caps() const noexcept { return caps_; }
    /// Reviews with one more capability from now on, e.g. the root of a scope the user just
    /// created (M2.111). The next sweep sees the scopes it can read.
    /// False (and nothing changes) when its capability set is full.
    [[nodiscard]] bool read_with(const core::Cap& cap) { return caps_.add(cap); }

private:
    const services::KnowledgeService* knowledge_;
    core::CapSet caps_;
};

}  // namespace aios::sim

#pragma once

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "aios/core/capability.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/sim/event_queue.hpp"

namespace aios::sim {

/// Finds Knowledge scopes nobody uses (roadmap M2.91): every `period` it looks at each scope
/// `caps` can read (list_scopes) and suggests those with no assert and no read for `idle`
/// (scope_activity). It only suggests; closing a scope stays `close_tree_plan` run through
/// CloseTreeRunner, one approved Step at a time.
///
/// A scope is unused since the latest assert or read anywhere in its subtree (the scopes under it
/// that `caps` can read, M2.99), whichever is later; reads count only when Knowledge has a read
/// clock. A whole unused subtree is suggested once, by its root, and dismissing that root keeps the
/// whole subtree; a scope is suggested on its own only while its parent's tree is in use. A scope
/// never written nor read has nothing to measure from and is not suggested. The user can dismiss a
/// suggestion to keep the scope: it is not suggested again while the scope stays unused from the
/// same time. Using the scope drops its suggestion or dismissal at the next sweep. It may be
/// destroyed with a sweep still queued: that sweep then does nothing.
class ScopeReview {
public:
    /// One unused scope, unused since `since`.
    struct Idle {
        core::ObjectId scope;
        core::Instant since{0};

        friend bool operator==(const Idle&, const Idle&) = default;
    };

    /// Throws std::invalid_argument when `period` is 0.
    ScopeReview(EventQueue& queue, const services::KnowledgeService& knowledge, const core::CapSet& caps,
                core::Instant idle, core::Instant period);
    ScopeReview(const ScopeReview&) = delete;
    ScopeReview& operator=(const ScopeReview&) = delete;
    ScopeReview(ScopeReview&&) = delete;
    ScopeReview& operator=(ScopeReview&&) = delete;
    ~ScopeReview() = default;

    /// Schedules a sweep every `period` from now, until `stop` or destruction. Starting twice
    /// changes nothing.
    void start();
    /// No further sweeps; the one already scheduled does nothing when it runs, even if this
    /// review has been destroyed by then.
    void stop() noexcept { running_ = false; }
    /// Reviews every scope `caps` can read at `now`, updating `pending()` and `dismissed()`.
    void sweep(core::Instant now);

    /// The suggestions, oldest first (by `since`, then scope id).
    [[nodiscard]] const std::vector<Idle>& pending() const noexcept { return pending_; }
    /// The user keeps the scope: drops the suggestion and remembers it. False if not pending.
    bool dismiss(core::ObjectId scope);
    /// The dismissals still in force, oldest first (by `since`, then scope id).
    [[nodiscard]] const std::vector<Idle>& dismissed() const noexcept { return dismissed_; }
    /// Takes back a dismissal: the next sweep suggests the scope again if it is still unused.
    /// False if not dismissed.
    bool reconsider(core::ObjectId scope);

    /// Since when a scope with `activity` counts as unused; nullopt if it was never written or read.
    [[nodiscard]] static std::optional<core::Instant> unused_since(const services::ScopeActivity& activity);

    /// What the user decided, to keep across a restart (M2.94): the suggestions and dismissals.
    struct State {
        std::vector<Idle> pending;
        std::vector<Idle> dismissed;

        friend bool operator==(const State&, const State&) = default;
    };
    [[nodiscard]] State state() const { return State{pending_, dismissed_}; }
    /// Replaces the suggestions and dismissals with a saved `state`, then sweeps at `now`. Nothing
    /// is trusted from it (review of #664): repeats go, a suggestion also dismissed stays only
    /// dismissed, and the sweep drops whatever no longer holds or is not idle long enough now.
    void restore(State state, core::Instant now);

    /// The service this review reads and the capabilities it reads with (M2.103).
    [[nodiscard]] const services::KnowledgeService& knowledge() const noexcept { return *knowledge_; }
    [[nodiscard]] const core::CapSet& caps() const noexcept { return caps_; }

private:
    void tick();

    EventQueue* queue_;
    const services::KnowledgeService* knowledge_;
    core::CapSet caps_;
    core::Instant idle_;
    core::Instant period_;
    bool running_{false};
    bool scheduled_{false};
    std::vector<Idle> pending_;
    std::vector<Idle> dismissed_;
    /// Queued ticks hold a weak reference to this, so one that runs after destruction does
    /// nothing instead of touching a dead object (review of #661).
    std::shared_ptr<ScopeReview*> self_ = std::make_shared<ScopeReview*>(this);
};

}  // namespace aios::sim

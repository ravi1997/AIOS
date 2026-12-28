#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "aios/core/capability.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"

namespace aios::sim {

/// Finds grants nobody uses (roadmap M2.86): the principals that can see records of a space but
/// have not recalled any of them (M2.84) for `idle`. It only names them; dropping their grants
/// is `MemoryService::unshare_all_plan` run through UnshareAllRunner, one approved Step at a time.
///
/// It counts from when the newest grant to a grantee was made (M2.87) or their latest recall,
/// whichever is later, so it keeps no state and can be called at any time. A grantee whose grant
/// times are unknown (their audit records left the log's window) is never named.
class ShareReview {
public:
    /// Reads with `caps` (Read on the reviewed spaces).
    ShareReview(const services::MemoryService& memory, const core::CapSet& caps, core::Instant idle)
        : memory_{&memory}, caps_{caps}, idle_{idle} {}

    /// The grantees of `space` idle at `now`, by principal. Refusals are `exposure`'s.
    [[nodiscard]] std::expected<std::vector<core::PrincipalId>, services::MemoryError> review(core::ObjectId space,
                                                                                              core::Instant now) const;

    /// Since when `e` counts as unused: its newest grant or latest recall, whichever is later;
    /// nullopt when its grant times are unknown.
    [[nodiscard]] static std::optional<core::Instant> unused_since(const services::Exposure& e);

private:
    const services::MemoryService* memory_;
    core::CapSet caps_;
    core::Instant idle_;
};

/// ShareReview on the simulator clock (roadmap M2.88): every `period` it reviews each open space
/// `caps` can read and keeps the idle grants as suggestions. It only suggests; dropping a grant
/// is still `unshare_all_plan` through UnshareAllRunner, one approved Step at a time.
///
/// The user can dismiss a suggestion to keep the grant: it is not suggested again while the
/// grantee stays idle from the same time. Once they recall something or are granted again, the
/// dismissal lapses, and going idle again is a new suggestion. A grant's time is its decision's
/// (M2.87), so a share decided no later than the dismissed idleness began but applied after the
/// dismissal does not lapse it (review of #658): TODO(roadmap M2.88a) key dismissals by grant
/// identity as well. A suggestion whose grantee is no
/// longer idle (or no longer sees the space) is dropped at the next sweep. The sweep must outlive
/// the queue's pending events, or be stopped first. It may be destroyed with a sweep still
/// queued: that sweep then does nothing.
class ShareReviewSweep {
public:
    /// One idle grantee of a space, unused since `since`.
    struct Idle {
        core::ObjectId space;
        core::PrincipalId with;
        core::Instant since{0};

        friend bool operator==(const Idle&, const Idle&) = default;
    };

    ShareReviewSweep(EventQueue& queue, const services::MemoryService& memory, const core::CapSet& caps,
                     core::Instant idle, core::Instant period);
    ShareReviewSweep(const ShareReviewSweep&) = delete;
    ShareReviewSweep& operator=(const ShareReviewSweep&) = delete;
    ShareReviewSweep(ShareReviewSweep&&) = delete;
    ShareReviewSweep& operator=(ShareReviewSweep&&) = delete;
    ~ShareReviewSweep() = default;

    /// Schedules a sweep every `period` from now, until `stop` or destruction. Starting twice
    /// changes nothing.
    void start();
    /// No further sweeps; the one already scheduled does nothing when it runs, even if this
    /// sweep has been destroyed or started again by then.
    void stop() noexcept;
    /// Reviews every open space `caps` can read at `now`, updating `pending()` and `dismissed()`.
    void sweep(core::Instant now);

    /// The suggestions, oldest first.
    [[nodiscard]] const std::vector<Idle>& pending() const noexcept { return pending_; }
    /// The user keeps the grant: drops the suggestion and remembers it. False if not pending.
    bool dismiss(core::ObjectId space, core::PrincipalId with);
    /// The dismissals still in force, oldest first.
    [[nodiscard]] const std::vector<Idle>& dismissed() const noexcept { return dismissed_; }
    /// Takes back a dismissal: the next sweep suggests it again if it is still idle. False if not
    /// dismissed.
    bool reconsider(core::ObjectId space, core::PrincipalId with);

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
    [[nodiscard]] const services::MemoryService& memory() const noexcept { return *memory_; }
    [[nodiscard]] const core::CapSet& caps() const noexcept { return caps_; }

private:
    void tick(std::uint64_t generation);

    EventQueue* queue_;
    const services::MemoryService* memory_;
    core::CapSet caps_;
    core::Instant idle_;
    core::Instant period_;
    bool running_{false};
    bool scheduled_{false};
    std::uint64_t generation_{0};  ///< Bumped by stop, so ticks queued before it do nothing.
    std::vector<Idle> pending_;
    std::vector<Idle> dismissed_;
    /// Queued ticks hold a weak reference to this, so one that runs after destruction does
    /// nothing instead of touching a dead object (review of #658).
    std::shared_ptr<ShareReviewSweep*> self_ = std::make_shared<ShareReviewSweep*>(this);
};

}  // namespace aios::sim

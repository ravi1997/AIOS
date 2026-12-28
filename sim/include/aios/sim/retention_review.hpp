#pragma once

#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "aios/core/capability.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"

namespace aios::sim {

/// Finds Memory records their owner no longer uses (roadmap M2.92): every `period` it looks at
/// each open space `caps` can read and suggests the records not recalled by the owner for `idle`
/// (recall_stats; a record never recalled counts from when it was recorded). Forgetting a record
/// also forgets the records citing it, transitively, so a record is suggested only while every
/// one of those is unused too (M2.97). It only suggests; forgetting stays an approved
/// memory.forget Step.
///
/// The user can dismiss a suggestion to keep the record: it is not suggested again while it stays
/// unused from the same time. A recall by the owner, or the record being erased, drops its
/// suggestion or dismissal at the next sweep. It may be destroyed with a sweep still queued: that
/// sweep then does nothing.
class RetentionReview {
public:
    /// One unused record of a space, unused since `since`.
    struct Idle {
        core::ObjectId space;
        core::ClaimId record;
        core::Instant since{0};

        friend bool operator==(const Idle&, const Idle&) = default;
    };

    /// Throws std::invalid_argument when `period` is 0.
    RetentionReview(EventQueue& queue, const services::MemoryService& memory, const core::CapSet& caps,
                    core::Instant idle, core::Instant period);
    RetentionReview(const RetentionReview&) = delete;
    RetentionReview& operator=(const RetentionReview&) = delete;
    RetentionReview(RetentionReview&&) = delete;
    RetentionReview& operator=(RetentionReview&&) = delete;
    ~RetentionReview() = default;

    /// Schedules a sweep every `period` from now, until `stop` or destruction. Starting twice
    /// changes nothing.
    void start();
    /// No further sweeps; the one already scheduled does nothing when it runs, even if this
    /// review has been destroyed by then.
    void stop() noexcept { running_ = false; }
    /// Reviews every open space `caps` can read at `now`, updating `pending()` and `dismissed()`.
    void sweep(core::Instant now);

    /// The suggestions, oldest first (by `since`, then space and record id).
    [[nodiscard]] const std::vector<Idle>& pending() const noexcept { return pending_; }
    /// The user keeps the record: drops the suggestion and remembers it. False if not pending.
    bool dismiss(core::ClaimId record);
    /// The dismissals still in force, oldest first (by `since`, then space and record id).
    [[nodiscard]] const std::vector<Idle>& dismissed() const noexcept { return dismissed_; }
    /// Takes back a dismissal: the next sweep suggests the record again if it is still unused.
    /// False if not dismissed.
    bool reconsider(core::ClaimId record);
    /// The records forgetting a pending `record` would erase with it (M2.102): every record
    /// citing it, transitively, by id, as of the last sweep; empty if it stands alone or is not
    /// pending. Shown with the suggestion so the user sees the whole cascade before approving.
    [[nodiscard]] std::vector<core::ClaimId> takes(core::ClaimId record) const;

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
    void tick();

    EventQueue* queue_;
    const services::MemoryService* memory_;
    core::CapSet caps_;
    core::Instant idle_;
    core::Instant period_;
    bool running_{false};
    bool scheduled_{false};
    std::vector<Idle> pending_;
    std::vector<Idle> dismissed_;
    std::map<core::ClaimId, std::vector<core::ClaimId>> takes_;  ///< Per pending record (M2.102).
    /// Queued ticks hold a weak reference to this, so one that runs after destruction does
    /// nothing instead of touching a dead object (review of #662).
    std::shared_ptr<RetentionReview*> self_ = std::make_shared<RetentionReview*>(this);
};

}  // namespace aios::sim

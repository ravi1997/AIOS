#pragma once

#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "aios/core/capability.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"
#include "aios/sim/review.hpp"

namespace aios::sim {

/// One unused record of a space, unused since `since` (RetentionReview::Idle).
struct IdleRecord {
    core::ObjectId space;
    core::ClaimId record;
    core::Instant since{0};

    friend bool operator==(const IdleRecord&, const IdleRecord&) = default;
    /// Oldest first, then space and record id: the documented order of pending() and dismissed().
    friend auto order_key(const IdleRecord& i) noexcept { return std::tuple{i.since, i.space.v, i.record.v}; }
    friend auto operator<=>(const IdleRecord&, const IdleRecord&) = default;
};

/// Finds Memory records their owner no longer uses (roadmap M2.92): every `period` it looks at
/// each open space `caps` can read and suggests the records not recalled by the owner for `idle`
/// (recall_stats; a record never recalled counts from when it was recorded). Forgetting a record
/// also forgets the records citing it, transitively, so a record is suggested only while every
/// one of those is unused too and none is dismissed (M2.97). It only suggests; forgetting stays an
/// approved memory.forget Step.
///
/// Scheduling, dismissal and saved state are Review's: a recall by the owner, or the record being
/// erased, drops its suggestion or dismissal at the next sweep.
class RetentionReview : public Review<RetentionReview, IdleRecord> {
public:
    using Idle = IdleRecord;

    /// Throws std::invalid_argument when `period` is 0.
    RetentionReview(EventQueue& queue, const services::MemoryService& memory, const core::CapSet& caps,
                    core::Instant idle, core::Instant period)
        : Review{queue, idle, period}, memory_{&memory}, caps_{caps} {}

    /// Reviews every open space `caps` can read at `now`, updating `pending()` and `dismissed()`.
    void sweep(core::Instant now);
    /// The user keeps the record: drops the suggestion and remembers it. False if not pending.
    bool dismiss(core::ClaimId record);
    /// Takes back a dismissal: the next sweep suggests the record again if it is still unused.
    /// False if not dismissed.
    bool reconsider(core::ClaimId record);
    /// The records forgetting a pending `record` would erase with it (M2.102): every record
    /// citing it, transitively, by id, as of the last sweep; empty if it stands alone or is not
    /// pending. Shown with the suggestion so the user sees the whole cascade before approving.
    [[nodiscard]] std::vector<core::ClaimId> takes(core::ClaimId record) const;

    /// The service this review reads and the capabilities it reads with (M2.103).
    [[nodiscard]] const services::MemoryService& memory() const noexcept { return *memory_; }
    [[nodiscard]] const core::CapSet& caps() const noexcept { return caps_; }

private:
    const services::MemoryService* memory_;
    core::CapSet caps_;
    std::map<core::ClaimId, std::vector<core::ClaimId>> takes_;  ///< Per pending record (M2.102).
};

}  // namespace aios::sim

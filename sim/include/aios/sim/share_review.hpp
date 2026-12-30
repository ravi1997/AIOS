#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "aios/core/capability.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"
#include "aios/sim/review.hpp"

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

/// One idle grantee of a space, unused since `since` (ShareReviewSweep::Idle).
struct IdleGrant {
    core::ObjectId space;
    core::PrincipalId with;
    core::Instant since{0};
    /// The grant decisions it is idle under (Exposure::grants, M2.88a): a dismissal holds only
    /// while they stay the same, so any re-grant lapses it.
    std::vector<core::AuditId> grants{};  // NOLINT(readability-redundant-member-init): keeps shorter inits warning-free

    friend bool operator==(const IdleGrant&, const IdleGrant&) = default;
    /// Oldest first, then space and grantee id (review of #664): the documented order of pending() and dismissed().
    friend auto order_key(const IdleGrant& i) noexcept {
        return std::tuple<core::Instant, std::uint64_t, std::uint64_t, const std::vector<core::AuditId>&>{
            i.since, i.space.v, i.with.v, i.grants};
    }
    friend auto operator<=>(const IdleGrant&, const IdleGrant&) = default;
};

/// ShareReview on the simulator clock (roadmap M2.88): every `period` it reviews each open space
/// `caps` can read and keeps the idle grants as suggestions. It only suggests; dropping a grant
/// is still `unshare_all_plan` through UnshareAllRunner, one approved Step at a time.
///
/// Scheduling, dismissal and saved state are Review's: a dismissed grantee is not suggested again
/// while idle from the same time. Once they recall something or are granted again, the dismissal
/// lapses, and going idle again is a new suggestion. A grant's time is its decision's (M2.87), so
/// dismissals are keyed by the grant decisions too (M2.88a): a share decided no later than the
/// dismissed idleness began but applied after the dismissal still lapses it (review of #658). A
/// suggestion whose grantee is no longer idle (or no longer sees the space) is dropped at the next
/// sweep.
class ShareReviewSweep : public Review<ShareReviewSweep, IdleGrant> {
public:
    using Idle = IdleGrant;

    /// Throws std::invalid_argument when `period` is 0.
    ShareReviewSweep(EventQueue& queue, const services::MemoryService& memory, const core::CapSet& caps,
                     core::Instant idle, core::Instant period)
        : Review{queue, idle, period}, memory_{&memory}, caps_{caps} {}

    /// Reviews every open space `caps` can read at `now`, updating `pending()` and `dismissed()`.
    void sweep(core::Instant now);
    /// The user keeps the grant: drops the suggestion and remembers it. False if not pending.
    bool dismiss(core::ObjectId space, core::PrincipalId with);
    /// Takes back a dismissal: the next sweep suggests it again if it is still idle. False if not
    /// dismissed.
    bool reconsider(core::ObjectId space, core::PrincipalId with);

    /// The service this review reads and the capabilities it reads with (M2.103).
    [[nodiscard]] const services::MemoryService& memory() const noexcept { return *memory_; }
    [[nodiscard]] const core::CapSet& caps() const noexcept { return caps_; }

private:
    const services::MemoryService* memory_;
    core::CapSet caps_;
};

}  // namespace aios::sim

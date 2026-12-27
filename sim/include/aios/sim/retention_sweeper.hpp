#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"

namespace aios::sim {

/// Drives Memory retention from the virtual clock: one sweep at each next retention deadline,
/// instead of polling. Call `arm()` after recording into Memory, changing a retention, or making
/// or shortening a timed share (M2.38), so a new earlier deadline gets its own sweep. A timed
/// share is invisible from its end time either way; the sweep only drops the stored grant. The sweeper must outlive the
/// queue's pending events.
class RetentionSweeper {
public:
    RetentionSweeper(EventQueue& queue, services::MemoryService& memory) : queue_{&queue}, memory_{&memory} {}
    RetentionSweeper(const RetentionSweeper&) = delete;
    RetentionSweeper& operator=(const RetentionSweeper&) = delete;
    RetentionSweeper(RetentionSweeper&&) = delete;
    RetentionSweeper& operator=(RetentionSweeper&&) = delete;
    ~RetentionSweeper() = default;

    /// Schedules a sweep at Memory's next deadline, unless one is already due no later.
    void arm();

    /// Records erased by sweeps so far.
    [[nodiscard]] std::size_t erased() const noexcept { return erased_; }
    /// Timed grants dropped by sweeps so far (M2.80); each is an Expired event in share_history.
    [[nodiscard]] std::uint64_t dropped_grants() const noexcept { return dropped_grants_; }
    /// True once a sweep left a due record in place (its tombstone could not be written). The
    /// sweeper then stops rather than spin; Memory has already failed closed.
    /// TODO(roadmap M1.7): resume after a user-signed recovery from audit exhaustion.
    [[nodiscard]] bool stalled() const noexcept { return stalled_; }

private:
    void sweep();

    EventQueue* queue_;
    services::MemoryService* memory_;
    std::optional<core::Instant> armed_;
    std::size_t erased_{0};
    std::uint64_t dropped_grants_{0};
    bool stalled_{false};
};

}  // namespace aios::sim

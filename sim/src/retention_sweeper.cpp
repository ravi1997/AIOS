#include "aios/sim/retention_sweeper.hpp"

#include <cstdint>

namespace aios::sim {

void RetentionSweeper::arm() {
    if (stalled_) {
        return;
    }
    const auto due = memory_->next_expiry();
    if (!due || (armed_ && *armed_ <= *due)) {
        return;
    }
    armed_ = due;
    queue_->schedule_at(*due, [this] { sweep(); });
}

void RetentionSweeper::sweep() {
    const core::Instant now = queue_->now();
    if (armed_ && *armed_ <= now) {
        armed_.reset();
    }
    // Count the grants this sweep dropped even if expire throws part-way: a drop that completed
    // stays done, so it must stay counted (review of #649).
    const std::uint64_t grants_before = memory_->expired_grants();
    try {
        erased_ += memory_->expire(now);
    } catch (...) {
        dropped_grants_ += memory_->expired_grants() - grants_before;
        throw;
    }
    dropped_grants_ += memory_->expired_grants() - grants_before;
    if (const auto due = memory_->next_expiry(); due && *due <= now) {
        stalled_ = true;
        return;
    }
    arm();
}

}  // namespace aios::sim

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
    const std::uint64_t grants_before = memory_->expired_grants();
    erased_ += memory_->expire(now);
    dropped_grants_ += memory_->expired_grants() - grants_before;
    if (const auto due = memory_->next_expiry(); due && *due <= now) {
        stalled_ = true;
        return;
    }
    arm();
}

}  // namespace aios::sim

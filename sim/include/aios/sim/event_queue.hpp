#pragma once

#include <cstdint>
#include <functional>
#include <queue>
#include <vector>

#include "aios/core/claim.hpp"

namespace aios::sim {

using core::Instant;

/// Deterministic discrete-event scheduler: one virtual clock, ties broken by insertion order.
/// Same seed and same schedule in, same order of events out.
class EventQueue {
public:
    using Action = std::function<void()>;

    void schedule_at(Instant when, Action action);
    void schedule_after(Instant delay, Action action) { schedule_at(now_ + delay, std::move(action)); }

    /// Run events until the queue is empty or `limit` is reached. Returns events run.
    std::size_t run(Instant limit = UINT64_MAX);

    [[nodiscard]] Instant now() const noexcept { return now_; }
    [[nodiscard]] bool empty() const noexcept { return queue_.empty(); }

private:
    struct Event {
        Instant when;
        std::uint64_t seq;
        Action action;
    };
    struct Later {
        bool operator()(const Event& a, const Event& b) const noexcept {
            return a.when != b.when ? a.when > b.when : a.seq > b.seq;
        }
    };

    std::priority_queue<Event, std::vector<Event>, Later> queue_;
    Instant now_{0};
    std::uint64_t next_seq_{0};
};

}  // namespace aios::sim

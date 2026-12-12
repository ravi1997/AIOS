#include "aios/sim/event_queue.hpp"

namespace aios::sim {

void EventQueue::schedule_at(Instant when, Action action) {
    queue_.push(Event{when < now_ ? now_ : when, next_seq_++, std::move(action)});
}

std::size_t EventQueue::run(Instant limit) {
    std::size_t count = 0;
    while (!queue_.empty() && queue_.top().when <= limit) {
        const Event ev = queue_.top();
        queue_.pop();
        now_ = ev.when;
        ev.action();
        ++count;
    }
    return count;
}

}  // namespace aios::sim

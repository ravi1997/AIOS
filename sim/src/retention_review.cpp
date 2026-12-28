#include "aios/sim/retention_review.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "aios/sim/review_state.hpp"

namespace aios::sim {

RetentionReview::RetentionReview(EventQueue& queue, const services::MemoryService& memory, const core::CapSet& caps,
                                 core::Instant idle, core::Instant period)
    : queue_{&queue}, memory_{&memory}, caps_{caps}, idle_{idle}, period_{period} {
    if (period == 0) {
        throw std::invalid_argument("RetentionReview period must be positive");
    }
}

void RetentionReview::start() {
    running_ = true;
    if (!scheduled_) {
        scheduled_ = true;
        queue_->schedule_after(period_, [self = std::weak_ptr<RetentionReview*>{self_}] {
            if (const auto alive = self.lock()) {
                (*alive)->tick();
            }
        });
    }
}

void RetentionReview::tick() {
    scheduled_ = false;
    if (!running_) {
        return;
    }
    sweep(queue_->now());
    start();
}

namespace {

// Oldest first, then space and record id: the documented order of pending() and dismissed().
void oldest_first(std::vector<RetentionReview::Idle>& list) {
    std::ranges::sort(list, {},
                      [](const RetentionReview::Idle& i) { return std::tuple{i.since, i.space.v, i.record.v}; });
}

}  // namespace

void RetentionReview::restore(State state, core::Instant now) {
    detail::normalize_review_state(state.pending, state.dismissed);
    oldest_first(state.dismissed);  // saved in any order; sweep() sorts pending
    // Strong guarantee (review of #664): if the checking sweep throws, the lists are as before.
    auto previous_pending = std::exchange(pending_, std::move(state.pending));
    auto previous_dismissed = std::exchange(dismissed_, std::move(state.dismissed));
    try {
        sweep(now);
    } catch (...) {
        pending_ = std::move(previous_pending);
        dismissed_ = std::move(previous_dismissed);
        throw;
    }
}

void RetentionReview::sweep(core::Instant now) {
    // Since when each record of each readable space has gone unrecalled by its owner.
    std::map<std::pair<core::ObjectId, core::ClaimId>, core::Instant> unused;
    for (const core::ObjectId space : memory_->open_spaces(caps_)) {
        const auto stats = memory_->recall_stats(caps_, space);
        if (!stats) {
            continue;  // e.g. the capability lapsed since open_spaces
        }
        for (const services::RecallStat& s : *stats) {
            unused.emplace(std::pair{space, s.record}, std::max(s.recorded_at, s.last_recall.value_or(s.recorded_at)));
        }
    }
    const auto same = [&](const Idle& i) {
        const auto it = unused.find({i.space, i.record});
        return it != unused.end() && it->second == i.since;
    };
    // A suggestion or dismissal lapses once the owner recalls the record or it is erased.
    // A suggestion must also still be idle long enough (a restored one may not be).
    std::erase_if(pending_, [&](const Idle& i) { return !same(i) || now < i.since || now - i.since < idle_; });
    std::erase_if(dismissed_, [&](const Idle& i) { return !same(i); });
    for (const auto& [key, since] : unused) {
        const Idle idle{key.first, key.second, since};
        if (now < since || now - since < idle_ || std::ranges::contains(pending_, idle) ||
            std::ranges::contains(dismissed_, idle)) {
            continue;
        }
        pending_.push_back(idle);
    }
    oldest_first(pending_);  // not (space, record) order (as for ScopeReview, review of #661)
}

bool RetentionReview::dismiss(core::ClaimId record) {
    const auto it = std::ranges::find(pending_, record, &Idle::record);
    if (it == pending_.end()) {
        return false;
    }
    dismissed_.push_back(*it);
    pending_.erase(it);
    oldest_first(dismissed_);
    return true;
}

bool RetentionReview::reconsider(core::ClaimId record) {
    return std::erase_if(dismissed_, [&](const Idle& i) { return i.record == record; }) > 0;
}

}  // namespace aios::sim

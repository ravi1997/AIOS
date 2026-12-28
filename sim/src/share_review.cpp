#include "aios/sim/share_review.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "aios/sim/review_state.hpp"

namespace aios::sim {

std::optional<core::Instant> ShareReview::unused_since(const services::Exposure& e) {
    if (!e.granted_at) {
        return std::nullopt;  // when it was granted is unknown, so it cannot be called idle
    }
    // Counts from the newest grant (M2.87) or the latest recall, whichever is later.
    return std::max(*e.granted_at, e.last_recall.value_or(*e.granted_at));
}

std::expected<std::vector<core::PrincipalId>, services::MemoryError> ShareReview::review(core::ObjectId space,
                                                                                         core::Instant now) const {
    const auto exposed = memory_->exposure(caps_, space, now);
    if (!exposed) {
        return std::unexpected(exposed.error());
    }
    std::vector<core::PrincipalId> idle;
    for (const services::Exposure& e : *exposed) {
        const auto since = unused_since(e);
        if (since && now >= *since && now - *since >= idle_) {
            idle.push_back(e.with);
        }
    }
    return idle;
}

ShareReviewSweep::ShareReviewSweep(EventQueue& queue, const services::MemoryService& memory, const core::CapSet& caps,
                                   core::Instant idle, core::Instant period)
    : queue_{&queue}, memory_{&memory}, caps_{caps}, idle_{idle}, period_{period} {
    if (period == 0) {
        throw std::invalid_argument("ShareReviewSweep period must be positive");
    }
}

void ShareReviewSweep::start() {
    running_ = true;
    if (!scheduled_) {
        scheduled_ = true;
        // A tick queued before a stop carries an older generation and does nothing, so a restart
        // sweeps a full period after it (review of #658).
        queue_->schedule_after(period_, [self = std::weak_ptr<ShareReviewSweep*>{self_}, generation = generation_] {
            if (const auto alive = self.lock()) {
                (*alive)->tick(generation);
            }
        });
    }
}

void ShareReviewSweep::stop() noexcept {
    running_ = false;
    scheduled_ = false;
    ++generation_;
}

void ShareReviewSweep::tick(std::uint64_t generation) {
    if (generation != generation_) {
        return;  // queued before a stop
    }
    scheduled_ = false;
    if (!running_) {
        return;
    }
    sweep(queue_->now());
    start();
}

namespace {

// Oldest first, then space and grantee id: the documented order of pending() and dismissed()
// (review of #664).
void oldest_first(std::vector<ShareReviewSweep::Idle>& list) {
    std::ranges::sort(list, {},
                      [](const ShareReviewSweep::Idle& i) { return std::tuple{i.since, i.space.v, i.with.v}; });
}

}  // namespace

void ShareReviewSweep::restore(State state, core::Instant now) {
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

void ShareReviewSweep::sweep(core::Instant now) {
    // Since when each grantee of each readable space has been unused, idle or not.
    std::map<std::pair<core::ObjectId, core::PrincipalId>, core::Instant> unused;
    for (const core::ObjectId space : memory_->open_spaces(caps_)) {
        const auto exposed = memory_->exposure(caps_, space, now);
        if (!exposed) {
            continue;  // e.g. the capability lapsed since open_spaces
        }
        for (const services::Exposure& e : *exposed) {
            if (const auto since = ShareReview::unused_since(e)) {
                unused.emplace(std::pair{space, e.with}, *since);
            }
        }
    }
    const auto same = [&](const Idle& i) {
        const auto it = unused.find({i.space, i.with});
        return it != unused.end() && it->second == i.since;
    };
    // A suggestion or dismissal lapses once the grantee used the grant, was granted again, or
    // lost it.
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
    oldest_first(pending_);
}

bool ShareReviewSweep::dismiss(core::ObjectId space, core::PrincipalId with) {
    const auto it = std::ranges::find_if(pending_, [&](const Idle& i) { return i.space == space && i.with == with; });
    if (it == pending_.end()) {
        return false;
    }
    dismissed_.push_back(*it);
    pending_.erase(it);
    oldest_first(dismissed_);
    return true;
}

bool ShareReviewSweep::reconsider(core::ObjectId space, core::PrincipalId with) {
    return std::erase_if(dismissed_, [&](const Idle& i) { return i.space == space && i.with == with; }) > 0;
}

}  // namespace aios::sim

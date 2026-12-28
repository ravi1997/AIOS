#include "aios/sim/retention_review.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <set>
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
    using Key = std::pair<core::ObjectId, core::ClaimId>;
    std::map<Key, core::Instant> unused;
    std::map<Key, std::vector<core::ClaimId>> cited_by;
    for (const core::ObjectId space : memory_->open_spaces(caps_)) {
        auto stats = memory_->recall_stats(caps_, space);
        if (!stats) {
            continue;  // e.g. the capability lapsed since open_spaces
        }
        for (services::RecallStat& s : *stats) {
            unused.emplace(Key{space, s.record}, std::max(s.recorded_at, s.last_recall.value_or(s.recorded_at)));
            cited_by.emplace(Key{space, s.record}, std::move(s.cited_by));
        }
    }
    const auto idle_at_now = [&](const Key& k) {
        const auto it = unused.find(k);
        return it != unused.end() && now >= it->second && now - it->second >= idle_;
    };
    const auto kept = [&](const Key& k) {
        return std::ranges::any_of(dismissed_,
                                   [&](const Idle& d) { return d.space == k.first && d.record == k.second; });
    };
    // Forgetting a record forgets every record citing it, transitively (M2.97): suggest it only
    // when all of those are unused too, and none is one the user chose to keep (review of #667).
    const auto cascade_idle = [&](const Key& root) {
        std::vector<Key> todo{root};
        std::set<Key> seen{root};
        while (!todo.empty()) {
            const Key k = todo.back();
            todo.pop_back();
            if (!idle_at_now(k) || (k != root && kept(k))) {
                return false;
            }
            for (const core::ClaimId next : cited_by[k]) {
                if (const Key n{k.first, next}; seen.insert(n).second) {
                    todo.push_back(n);
                }
            }
        }
        return true;
    };
    const auto same = [&](const Idle& i) {
        const auto it = unused.find({i.space, i.record});
        return it != unused.end() && it->second == i.since;
    };
    // A suggestion or dismissal lapses once the owner recalls the record or it is erased.
    // A suggestion must also still be idle long enough (a restored one may not be).
    std::erase_if(pending_, [&](const Idle& i) { return !same(i) || now < i.since || now - i.since < idle_; });
    std::erase_if(dismissed_, [&](const Idle& i) { return !same(i); });
    // Strong guarantee (review of #672): the new list and cascade cache are built aside and published
    // together, so a throw (allocation failure) leaves pending() and takes() as they were.
    std::vector<Idle> pending = pending_;
    for (const auto& [key, since] : unused) {
        const Idle idle{key.first, key.second, since};
        if (std::ranges::contains(pending, idle) || std::ranges::contains(dismissed_, idle) || !cascade_idle(key)) {
            continue;
        }
        pending.push_back(idle);
    }
    // A pending suggestion whose cascade is no longer all unused is withdrawn.
    std::erase_if(pending, [&](const Idle& i) { return !cascade_idle(Key{i.space, i.record}); });
    oldest_first(pending);  // not (space, record) order (as for ScopeReview, review of #661)
    // What each suggestion would take along (M2.102).
    decltype(takes_) takes;
    for (const Idle& i : pending) {
        std::set<core::ClaimId> along;
        std::vector<Key> todo{Key{i.space, i.record}};
        while (!todo.empty()) {
            const Key k = todo.back();
            todo.pop_back();
            const auto cites = cited_by.find(k);
            if (cites == cited_by.end()) {
                continue;
            }
            for (const core::ClaimId next : cites->second) {
                if (next != i.record && along.insert(next).second) {
                    todo.emplace_back(k.first, next);
                }
            }
        }
        takes.emplace(i.record, std::vector<core::ClaimId>(along.begin(), along.end()));
    }
    pending_.swap(pending);
    takes_.swap(takes);
}

std::vector<core::ClaimId> RetentionReview::takes(core::ClaimId record) const {
    const auto it = takes_.find(record);
    return it == takes_.end() ? std::vector<core::ClaimId>{} : it->second;
}

bool RetentionReview::dismiss(core::ClaimId record) {
    const auto it = std::ranges::find(pending_, record, &Idle::record);
    if (it == pending_.end()) {
        return false;
    }
    dismissed_.push_back(*it);
    pending_.erase(it);
    oldest_first(dismissed_);
    takes_.erase(record);  // only pending records take anything (review of #672)
    // A suggestion whose forgetting would take the kept record along is withdrawn now, not at
    // the next sweep (review of #673): the next sweep would not suggest it either.
    std::erase_if(pending_, [&](const Idle& i) {
        const auto t = takes_.find(i.record);
        if (t == takes_.end() || !std::ranges::contains(t->second, record)) {
            return false;
        }
        takes_.erase(t);
        return true;
    });
    return true;
}

bool RetentionReview::reconsider(core::ClaimId record) {
    return std::erase_if(dismissed_, [&](const Idle& i) { return i.record == record; }) > 0;
}

}  // namespace aios::sim

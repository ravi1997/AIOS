#include "aios/sim/retention_review.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <utility>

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

void RetentionReview::restore(State state, core::Instant now) {
    detail::normalize_review_state(state.pending, state.dismissed);
    pending_ = std::move(state.pending);
    dismissed_ = std::move(state.dismissed);
    sweep(now);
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
    for (const auto& [key, since] : unused) {
        const Idle idle{key.first, key.second, since};
        if (std::ranges::contains(pending_, idle) || std::ranges::contains(dismissed_, idle) || !cascade_idle(key)) {
            continue;
        }
        pending_.push_back(idle);
    }
    // A pending suggestion whose cascade is no longer all unused is withdrawn.
    std::erase_if(pending_, [&](const Idle& i) { return !cascade_idle(Key{i.space, i.record}); });
    // What each suggestion would take along (M2.102).
    takes_.clear();
    for (const Idle& i : pending_) {
        std::set<core::ClaimId> along;
        std::vector<Key> todo{Key{i.space, i.record}};
        while (!todo.empty()) {
            const Key k = todo.back();
            todo.pop_back();
            for (const core::ClaimId next : cited_by[k]) {
                if (next != i.record && along.insert(next).second) {
                    todo.emplace_back(k.first, next);
                }
            }
        }
        takes_.emplace(i.record, std::vector<core::ClaimId>(along.begin(), along.end()));
    }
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

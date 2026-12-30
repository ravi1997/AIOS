#include "aios/sim/retention_review.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace aios::sim {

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
        return it != unused.end() && idle_at(it->second, now);
    };
    const auto kept = [&](const Key& k) {
        return std::ranges::any_of(dismissed(),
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
    // A suggestion or dismissal lapses once the owner recalls the record or it is erased; a
    // suggestion is withdrawn once its cascade is no longer all unused.
    std::vector<Idle> found;
    found.reserve(unused.size());
    for (const auto& [key, since] : unused) {
        found.push_back(Idle{key.first, key.second, since});
    }
    // Strong guarantee (review of #672): the cascade cache is built aside and published only once
    // the lists are updated too, so a throw (allocation failure) leaves pending() and takes() as
    // they were.
    decltype(takes_) takes;
    all_or_nothing([&] {
        update(now, found, [&](const Idle& i) { return cascade_idle(Key{i.space, i.record}); });
        // What each suggestion would take along (M2.102).
        for (const Idle& i : pending()) {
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
    });
    takes_.swap(takes);
}

std::vector<core::ClaimId> RetentionReview::takes(core::ClaimId record) const {
    const auto it = takes_.find(record);
    return it == takes_.end() ? std::vector<core::ClaimId>{} : it->second;
}

bool RetentionReview::dismiss(core::ClaimId record) {
    if (!dismiss_if([&](const Idle& i) { return i.record == record; })) {
        return false;
    }
    takes_.erase(record);  // only pending records take anything (review of #672)
    // A suggestion whose forgetting would take the kept record along is withdrawn now, not at
    // the next sweep (review of #673): the next sweep would not suggest it either.
    withdraw_if([&](const Idle& i) {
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
    return reconsider_if([&](const Idle& i) { return i.record == record; });
}

}  // namespace aios::sim

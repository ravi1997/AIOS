#include "aios/sim/scope_review.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "aios/sim/review_state.hpp"

namespace aios::sim {

ScopeReview::ScopeReview(EventQueue& queue, const services::KnowledgeService& knowledge, const core::CapSet& caps,
                         core::Instant idle, core::Instant period)
    : queue_{&queue}, knowledge_{&knowledge}, caps_{caps}, idle_{idle}, period_{period} {
    if (period == 0) {
        throw std::invalid_argument("ScopeReview period must be positive");
    }
}

std::optional<core::Instant> ScopeReview::unused_since(const services::ScopeActivity& activity) {
    const auto& a = activity.last_assert;
    const auto& r = activity.last_read;
    if (a && r) {
        return std::max(*a, *r);
    }
    return a ? a : r;
}

void ScopeReview::start() {
    running_ = true;
    if (!scheduled_) {
        scheduled_ = true;
        queue_->schedule_after(period_, [self = std::weak_ptr<ScopeReview*>{self_}] {
            if (const auto alive = self.lock()) {
                (*alive)->tick();
            }
        });
    }
}

void ScopeReview::tick() {
    scheduled_ = false;
    if (!running_) {
        return;
    }
    sweep(queue_->now());
    start();
}

namespace {

// Oldest first, then lowest scope id: the documented order of pending() and dismissed().
void oldest_first(std::vector<ScopeReview::Idle>& list) {
    std::ranges::sort(list, {}, [](const ScopeReview::Idle& i) { return std::pair{i.since, i.scope.v}; });
}

}  // namespace

void ScopeReview::restore(State state, core::Instant now) {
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

void ScopeReview::sweep(core::Instant now) {
    // Since when each readable scope's whole subtree has been unused (M2.99).
    const std::vector<services::ScopeEntry> scopes = knowledge_->list_scopes(caps_);
    std::map<core::ObjectId, core::Instant> tree_unused;
    for (const services::ScopeEntry& entry : scopes) {
        const auto activity = knowledge_->scope_activity_tree(caps_, entry.scope);
        if (!activity) {
            continue;  // e.g. the capability lapsed since list_scopes
        }
        if (const auto since = unused_since(*activity)) {
            tree_unused.emplace(entry.scope, *since);
        }
    }
    const auto tree_idle = [&](core::ObjectId scope) {
        const auto it = tree_unused.find(scope);
        return it != tree_unused.end() && now >= it->second && now - it->second >= idle_;
    };
    // A subtree is suggested once, by its root: a scope whose parent's tree is idle too is left
    // to the parent's suggestion.
    std::map<core::ObjectId, core::Instant> unused;
    for (const services::ScopeEntry& entry : scopes) {
        const auto it = tree_unused.find(entry.scope);
        if (it != tree_unused.end() && !(tree_idle(entry.scope) && tree_idle(entry.parent))) {
            unused.emplace(entry.scope, it->second);
        }
    }
    const auto same = [&](const Idle& i) {
        const auto it = unused.find(i.scope);
        return it != unused.end() && it->second == i.since;
    };
    // A suggestion or dismissal lapses once the scope is used again or can no longer be read.
    // A suggestion must also still be idle long enough (a restored one may not be).
    std::erase_if(pending_, [&](const Idle& i) { return !same(i) || now < i.since || now - i.since < idle_; });
    std::erase_if(dismissed_, [&](const Idle& i) { return !same(i); });
    for (const auto& [scope, since] : unused) {
        const Idle idle{scope, since};
        if (now < since || now - since < idle_ || std::ranges::contains(pending_, idle) ||
            std::ranges::contains(dismissed_, idle)) {
            continue;
        }
        pending_.push_back(idle);
    }
    oldest_first(pending_);  // review of #661: not scope id order
}

bool ScopeReview::dismiss(core::ObjectId scope) {
    const auto it = std::ranges::find(pending_, scope, &Idle::scope);
    if (it == pending_.end()) {
        return false;
    }
    dismissed_.push_back(*it);
    pending_.erase(it);
    oldest_first(dismissed_);
    return true;
}

bool ScopeReview::reconsider(core::ObjectId scope) {
    return std::erase_if(dismissed_, [&](const Idle& i) { return i.scope == scope; }) > 0;
}

}  // namespace aios::sim

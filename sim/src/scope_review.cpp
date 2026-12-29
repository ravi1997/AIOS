#include "aios/sim/scope_review.hpp"

#include <algorithm>
#include <map>
#include <utility>
#include <vector>

namespace aios::sim {

std::optional<core::Instant> ScopeReview::unused_since(const services::ScopeActivity& activity) {
    const auto& a = activity.last_assert;
    const auto& r = activity.last_read;
    if (a && r) {
        return std::max(*a, *r);
    }
    return a ? a : r;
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
        return it != tree_unused.end() && idle_at(it->second, now);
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
    // A suggestion or dismissal lapses once the scope is used again or can no longer be read.
    std::vector<Idle> found;
    found.reserve(unused.size());
    for (const auto& [scope, since] : unused) {
        found.push_back(Idle{scope, since});
    }
    update(now, found, [](const Idle&) { return true; });
}

bool ScopeReview::dismiss(core::ObjectId scope) {
    return dismiss_if([&](const Idle& i) { return i.scope == scope; });
}

bool ScopeReview::reconsider(core::ObjectId scope) {
    return reconsider_if([&](const Idle& i) { return i.scope == scope; });
}

}  // namespace aios::sim

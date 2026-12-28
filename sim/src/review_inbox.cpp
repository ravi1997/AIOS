#include "aios/sim/review_inbox.hpp"

#include <algorithm>
#include <tuple>

namespace aios::sim {

std::vector<ReviewInbox::Item> ReviewInbox::collect(bool pending) const {
    std::vector<Item> out;
    if (shares_ != nullptr) {
        for (const auto& i : pending ? shares_->pending() : shares_->dismissed()) {
            out.push_back(Item{Item::Kind::Share, i.space, i.with, std::nullopt, i.since});
        }
    }
    if (scopes_ != nullptr) {
        for (const auto& i : pending ? scopes_->pending() : scopes_->dismissed()) {
            out.push_back(Item{Item::Kind::Scope, i.scope, std::nullopt, std::nullopt, i.since});
        }
    }
    if (retention_ != nullptr) {
        for (const auto& i : pending ? retention_->pending() : retention_->dismissed()) {
            out.push_back(Item{Item::Kind::Retention, i.space, std::nullopt, i.record, i.since});
        }
    }
    std::ranges::sort(out, [](const Item& a, const Item& b) {
        return std::tuple{a.since, a.kind, a.target, a.with, a.record} <
               std::tuple{b.since, b.kind, b.target, b.with, b.record};
    });
    return out;
}

std::vector<ReviewInbox::Item> ReviewInbox::items() const {
    return collect(true);
}

std::vector<ReviewInbox::Item> ReviewInbox::dismissed() const {
    return collect(false);
}

bool ReviewInbox::dismiss(const Item& item) {
    // Only the suggestion standing now, all of it: one that lapsed and came back with a new
    // `since` is a different suggestion (review of #666).
    if (!std::ranges::contains(items(), item)) {
        return false;
    }
    switch (item.kind) {
        case Item::Kind::Share: return shares_ != nullptr && item.with && shares_->dismiss(item.target, *item.with);
        case Item::Kind::Scope: return scopes_ != nullptr && scopes_->dismiss(item.target);
        case Item::Kind::Retention: return retention_ != nullptr && item.record && retention_->dismiss(*item.record);
    }
    return false;
}

bool ReviewInbox::reconsider(const Item& item) {
    if (!std::ranges::contains(dismissed(), item)) {
        return false;
    }
    switch (item.kind) {
        case Item::Kind::Share: return shares_ != nullptr && item.with && shares_->reconsider(item.target, *item.with);
        case Item::Kind::Scope: return scopes_ != nullptr && scopes_->reconsider(item.target);
        case Item::Kind::Retention: return retention_ != nullptr && item.record && retention_->reconsider(*item.record);
    }
    return false;
}

}  // namespace aios::sim

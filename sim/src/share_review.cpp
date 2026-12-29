#include "aios/sim/share_review.hpp"

#include <algorithm>
#include <map>
#include <utility>
#include <vector>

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

void ShareReviewSweep::sweep(core::Instant now) {
    // Since when each grantee of each readable space has been unused, idle or not, and under
    // which grant decisions (M2.88a).
    std::map<std::pair<core::ObjectId, core::PrincipalId>, std::pair<core::Instant, std::vector<core::AuditId>>> unused;
    for (const core::ObjectId space : memory_->open_spaces(caps_)) {
        const auto exposed = memory_->exposure(caps_, space, now);
        if (!exposed) {
            continue;  // e.g. the capability lapsed since open_spaces
        }
        for (const services::Exposure& e : *exposed) {
            if (const auto since = ShareReview::unused_since(e)) {
                unused.emplace(std::pair{space, e.with}, std::pair{*since, e.grants});
            }
        }
    }
    // A suggestion or dismissal lapses once the grantee used the grant, was granted again, or
    // lost it.
    std::vector<Idle> found;
    found.reserve(unused.size());
    for (auto& [key, at] : unused) {
        found.push_back(Idle{key.first, key.second, at.first, std::move(at.second)});
    }
    update(now, found, [](const Idle&) { return true; });
}

bool ShareReviewSweep::dismiss(core::ObjectId space, core::PrincipalId with) {
    return dismiss_if([&](const Idle& i) { return i.space == space && i.with == with; });
}

bool ShareReviewSweep::reconsider(core::ObjectId space, core::PrincipalId with) {
    return reconsider_if([&](const Idle& i) { return i.space == space && i.with == with; });
}

}  // namespace aios::sim

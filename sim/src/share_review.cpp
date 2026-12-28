#include "aios/sim/share_review.hpp"

#include <algorithm>
#include <set>

namespace aios::sim {

std::expected<std::vector<core::PrincipalId>, services::MemoryError> ShareReview::review(core::ObjectId space,
                                                                                         core::Instant now) {
    const auto exposed = memory_->exposure(caps_, space, now);
    if (!exposed) {
        return std::unexpected(exposed.error());
    }
    std::set<core::PrincipalId> seen;
    std::vector<core::PrincipalId> idle;
    for (const services::Exposure& e : *exposed) {
        seen.insert(e.with);
        const core::Instant first = first_seen_.try_emplace({space, e.with}, now).first->second;
        const core::Instant since = std::max(first, e.last_recall.value_or(first));
        if (now >= since && now - since >= idle_) {
            idle.push_back(e.with);
        }
    }
    // A grantee that can no longer see the space starts a new count if granted again.
    std::erase_if(first_seen_,
                  [&](const auto& entry) { return entry.first.first == space && !seen.contains(entry.first.second); });
    return idle;
}

}  // namespace aios::sim

#include "aios/sim/share_review.hpp"

#include <algorithm>

namespace aios::sim {

std::expected<std::vector<core::PrincipalId>, services::MemoryError> ShareReview::review(core::ObjectId space,
                                                                                         core::Instant now) const {
    const auto exposed = memory_->exposure(caps_, space, now);
    if (!exposed) {
        return std::unexpected(exposed.error());
    }
    std::vector<core::PrincipalId> idle;
    for (const services::Exposure& e : *exposed) {
        if (!e.granted_at) {
            continue;  // when it was granted is unknown, so it cannot be called idle
        }
        // Counts from the newest grant (M2.87) or the latest recall, whichever is later.
        const core::Instant since = std::max(*e.granted_at, e.last_recall.value_or(*e.granted_at));
        if (now >= since && now - since >= idle_) {
            idle.push_back(e.with);
        }
    }
    return idle;
}

}  // namespace aios::sim

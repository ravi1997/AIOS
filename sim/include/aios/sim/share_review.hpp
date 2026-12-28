#pragma once

#include <expected>
#include <map>
#include <utility>
#include <vector>

#include "aios/core/capability.hpp"
#include "aios/services/memory.hpp"

namespace aios::sim {

/// Finds grants nobody uses (roadmap M2.86): the principals that can see records of a space but
/// have not recalled any of them (M2.84) for `idle`. It only names them; dropping their grants
/// is `MemoryService::unshare_all_plan` run through UnshareAllRunner, one approved Step at a time.
///
/// Memory does not record when a grant was made, so the review counts from when it first saw a
/// grantee: call `review` periodically. A grantee that stops being able to see the space is
/// forgotten, so a later grant starts a new count, but only if a review ran while the grantee
/// could see nothing: a grant revoked and given again between two reviews keeps the old count
/// (review of #656). TODO(roadmap M2.87): count from the time each grant was made instead, which
/// needs no sampling and gives every new grant a fresh count.
class ShareReview {
public:
    /// Reads with `caps` (Read on the reviewed spaces).
    ShareReview(const services::MemoryService& memory, const core::CapSet& caps, core::Instant idle)
        : memory_{&memory}, caps_{caps}, idle_{idle} {}

    /// The grantees of `space` idle at `now`, by principal. Refusals are `exposure`'s.
    std::expected<std::vector<core::PrincipalId>, services::MemoryError> review(core::ObjectId space,
                                                                                core::Instant now);

private:
    const services::MemoryService* memory_;
    core::CapSet caps_;
    core::Instant idle_;
    std::map<std::pair<core::ObjectId, core::PrincipalId>, core::Instant> first_seen_;
};

}  // namespace aios::sim

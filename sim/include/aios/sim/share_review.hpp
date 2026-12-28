#pragma once

#include <expected>
#include <vector>

#include "aios/core/capability.hpp"
#include "aios/services/memory.hpp"

namespace aios::sim {

/// Finds grants nobody uses (roadmap M2.86): the principals that can see records of a space but
/// have not recalled any of them (M2.84) for `idle`. It only names them; dropping their grants
/// is `MemoryService::unshare_all_plan` run through UnshareAllRunner, one approved Step at a time.
///
/// It counts from when the newest grant to a grantee was made (M2.87) or their latest recall,
/// whichever is later, so it keeps no state and can be called at any time. A grantee whose grant
/// times are unknown (their audit records left the log's window) is never named.
class ShareReview {
public:
    /// Reads with `caps` (Read on the reviewed spaces).
    ShareReview(const services::MemoryService& memory, const core::CapSet& caps, core::Instant idle)
        : memory_{&memory}, caps_{caps}, idle_{idle} {}

    /// The grantees of `space` idle at `now`, by principal. Refusals are `exposure`'s.
    [[nodiscard]] std::expected<std::vector<core::PrincipalId>, services::MemoryError> review(core::ObjectId space,
                                                                                              core::Instant now) const;

private:
    const services::MemoryService* memory_;
    core::CapSet caps_;
    core::Instant idle_;
};

}  // namespace aios::sim

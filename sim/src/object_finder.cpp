#include "aios/sim/object_finder.hpp"

#include <algorithm>
#include <limits>

#include "aios/services/authorization.hpp"

namespace aios::sim {

std::expected<std::vector<ObjectHit>, FindError> ObjectFinder::find(const core::CapSet& caps, ObjectId scope,
                                                                    std::string_view text, std::size_t k,
                                                                    services::AsOf t) const {
    // Widen the Claim window until k eligible objects are found or the Claims run out, so
    // Claims about hidden, deleted or already-found objects never crowd out an eligible one.
    // Each window is a prefix of the next (the ranking is total), so a rescan is exact.
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    std::size_t window = k > kMax / kClaimsPerObject ? kMax : k * kClaimsPerObject;
    std::vector<ObjectHit> hits;
    while (true) {
        auto claims = knowledge_->semantic_query(caps, scope, text, window, t);
        if (!claims) {
            return std::unexpected(claims.error().code == services::KnowledgeError::Code::NoEmbedder
                                       ? FindError::NoEmbedder
                                       : FindError::MissingCapability);
        }
        hits.clear();
        for (const core::Claim& c : *claims) {
            if (hits.size() == k) {
                break;
            }
            if (std::ranges::any_of(hits, [&](const ObjectHit& h) { return h.object == c.subject; })) {
                continue;  // already found through a more similar Claim
            }
            if (!services::grants_live(*table_, caps, c.subject, core::Rights::Read)) {
                continue;
            }
            if (const auto version = store_->version(c.subject)) {
                hits.push_back(ObjectHit{c.subject, *version, c.id});
            }
        }
        if (hits.size() == k || claims->size() < window || window == kMax) {
            break;
        }
        window = window > kMax / 2 ? kMax : window * 2;
    }
    return hits;
}

}  // namespace aios::sim

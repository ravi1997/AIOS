#include "aios/sim/object_finder.hpp"

#include <algorithm>
#include <limits>

#include "aios/services/authorization.hpp"

namespace aios::sim {

std::expected<std::vector<ObjectHit>, FindError> ObjectFinder::find(const core::CapSet& caps, ObjectId scope,
                                                                    std::string_view text, std::size_t k,
                                                                    services::AsOf t) const {
    const std::size_t fanout = k > std::numeric_limits<std::size_t>::max() / kClaimsPerObject
                                   ? std::numeric_limits<std::size_t>::max()
                                   : k * kClaimsPerObject;
    auto claims = knowledge_->semantic_query(caps, scope, text, fanout, t);
    if (!claims) {
        return std::unexpected(claims.error().code == services::KnowledgeError::Code::NoEmbedder
                                   ? FindError::NoEmbedder
                                   : FindError::MissingCapability);
    }
    std::vector<ObjectHit> hits;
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
    return hits;
}

}  // namespace aios::sim

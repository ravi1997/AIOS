#include "aios/services/claim_log.hpp"

#include <utility>

namespace aios::services {

bool Pattern::matches(const Claim& c) const {
    return (!subject || *subject == c.subject) && (!predicate || *predicate == c.predicate) &&
           (!object || *object == c.object);
}

namespace {

bool valid_at(const Claim& c, Instant t) {
    return c.valid_from <= t && (!c.valid_to || t < *c.valid_to);
}

}  // namespace

std::expected<void, ClaimLog::Error> ClaimLog::append(Claim claim) {
    if (index_.contains(claim.id)) {
        return std::unexpected(Error::DuplicateId);
    }
    if (!claims_.empty() && claim.recorded_at < claims_.back().recorded_at) {
        return std::unexpected(Error::RecordedOutOfOrder);
    }
    if (claim.valid_to && *claim.valid_to < claim.valid_from) {
        return std::unexpected(Error::InvalidInterval);
    }
    if (claim.supersedes) {
        if (!index_.contains(*claim.supersedes)) {
            return std::unexpected(Error::UnknownSuperseded);
        }
        if (superseded_by_.contains(*claim.supersedes)) {
            return std::unexpected(Error::AlreadySuperseded);
        }
    }

    // Strong exception guarantee: if any index update throws (allocation failure), undo the
    // earlier ones so no index ever points past the end of `claims_`.
    const std::size_t at = claims_.size();
    const ClaimId id = claim.id;
    const ObjectId subject = claim.subject;
    const std::optional<ClaimId> supersedes = claim.supersedes;
    claims_.push_back(std::move(claim));
    try {
        index_.emplace(id, at);
        if (supersedes) {
            superseded_by_.emplace(*supersedes, at);
        }
        by_subject_[subject].push_back(at);
    } catch (...) {
        index_.erase(id);
        if (supersedes) {
            superseded_by_.erase(*supersedes);
        }
        claims_.pop_back();
        throw;
    }
    return {};
}

bool ClaimLog::believed_at(std::size_t index, Instant known_at) const {
    const Claim& c = claims_[index];
    if (c.recorded_at > known_at) {
        return false;
    }
    const auto it = superseded_by_.find(c.id);
    return it == superseded_by_.end() || claims_[it->second].recorded_at > known_at;
}

std::vector<Claim> ClaimLog::query(const Pattern& pattern, AsOf t) const {
    std::vector<Claim> out;
    auto consider = [&](std::size_t i) {
        const Claim& c = claims_[i];
        if (pattern.matches(c) && believed_at(i, t.known_at) && valid_at(c, t.valid_at)) {
            out.push_back(c);
        }
    };
    if (pattern.subject) {
        if (const auto it = by_subject_.find(*pattern.subject); it != by_subject_.end()) {
            for (const std::size_t i : it->second) {
                consider(i);
            }
        }
        return out;
    }
    for (std::size_t i = 0; i < claims_.size(); ++i) {
        consider(i);
    }
    return out;
}

std::vector<Claim> ClaimLog::history(ObjectId subject) const {
    std::vector<Claim> out;
    if (const auto it = by_subject_.find(subject); it != by_subject_.end()) {
        out.reserve(it->second.size());
        for (const std::size_t i : it->second) {
            out.push_back(claims_[i]);
        }
    }
    return out;
}

const Claim* ClaimLog::find(ClaimId id) const {
    const auto it = index_.find(id);
    return it == index_.end() ? nullptr : &claims_[it->second];
}

std::optional<ClaimId> ClaimLog::superseded_by(ClaimId id, Instant known_at) const {
    const auto it = superseded_by_.find(id);
    if (it == superseded_by_.end() || claims_[it->second].recorded_at > known_at) {
        return std::nullopt;
    }
    return claims_[it->second].id;
}

bool ClaimLog::believed(ClaimId id, Instant known_at) const {
    const auto it = index_.find(id);
    return it != index_.end() && believed_at(it->second, known_at);
}

}  // namespace aios::services

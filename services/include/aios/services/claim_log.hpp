#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "aios/core/claim.hpp"
#include "aios/core/id.hpp"

namespace aios::services {

using core::Claim;
using core::ClaimId;
using core::Instant;
using core::ObjectId;

/// A point in both time axes: "what did the system believe at `known_at` about the world at
/// `valid_at`?" (bitemporal query).
struct AsOf {
    Instant valid_at{0};  ///< Valid time: when the fact holds in the world.
    Instant known_at{0};  ///< Record time: what the system had learned by then.
};

/// Which Claims a query selects. Unset fields match anything.
/// TODO(roadmap M2.2): graph patterns (variables joined across Claims) on top of this.
struct Pattern {
    std::optional<ObjectId> subject = std::nullopt;
    std::optional<std::string> predicate = std::nullopt;
    std::optional<std::string> object = std::nullopt;

    [[nodiscard]] bool matches(const Claim& c) const;
};

/// Append-only, bitemporal log of Claims: the storage under Knowledge and Memory.
///
/// Nothing is ever updated or deleted in place. A correction is a new Claim whose `supersedes`
/// names the old one; from the correction's `recorded_at` on, the old Claim is no longer
/// believed, but queries at an earlier `known_at` still return it. A retraction is a superseding
/// Claim with an empty valid interval (`valid_to == valid_from`).
///
/// Record time is monotonic: each append's `recorded_at` is at least the previous one's, so
/// "believed at T" is a prefix of the log. Supersession is linear: a Claim can be superseded at
/// most once, which keeps the history of a fact a chain rather than a tree.
class ClaimLog {
public:
    enum class Error : std::uint8_t {
        DuplicateId,
        RecordedOutOfOrder,
        UnknownSuperseded,
        AlreadySuperseded,
        InvalidInterval,
    };

    std::expected<void, Error> append(Claim claim);

    /// Claims that match `pattern`, were believed at `t.known_at` and are valid at `t.valid_at`,
    /// in append order.
    [[nodiscard]] std::vector<Claim> query(const Pattern& pattern, AsOf t) const;

    /// Every Claim ever recorded about `subject`, superseded ones included, in append order.
    [[nodiscard]] std::vector<Claim> history(ObjectId subject) const;

    /// The Claim with this id, or nullptr. Superseded Claims are still found.
    [[nodiscard]] const Claim* find(ClaimId id) const;

    /// The Claim that superseded `id`, if one had been recorded by `known_at`.
    [[nodiscard]] std::optional<ClaimId> superseded_by(ClaimId id, Instant known_at) const;

    /// True when `id` exists, was recorded by `known_at` and not superseded by then.
    [[nodiscard]] bool believed(ClaimId id, Instant known_at) const;

    [[nodiscard]] std::size_t size() const noexcept { return claims_.size(); }
    [[nodiscard]] const std::vector<Claim>& claims() const noexcept { return claims_; }

private:
    [[nodiscard]] bool believed_at(std::size_t index, Instant known_at) const;

    std::vector<Claim> claims_;
    std::map<ClaimId, std::size_t> index_;
    std::map<ClaimId, std::size_t> superseded_by_;  ///< old id -> index of the superseding Claim
    std::map<ObjectId, std::vector<std::size_t>> by_subject_;
};

}  // namespace aios::services

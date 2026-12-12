#pragma once

#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "aios/core/claim.hpp"
#include "aios/core/id.hpp"
#include "aios/services/claim_log.hpp"

namespace aios::sim {

/// Object names as Claims (roadmap M3.1b).
///
/// A name is not a mutable directory entry: binding records a `UserAsserted` Claim
/// (subject = object, predicate "name", object = the name) in an append-only bitemporal log.
/// A rename or unbind closes the old Claim's valid interval with a superseding correction, so
/// "what was this called at time T" stays answerable, both as known now and as known then.
/// A name belongs to at most one object at a time; an object has at most one name.
/// TODO(roadmap M3.2): binding and unbinding as Governor-checked Steps over a service contract.
class NameIndex {
public:
    enum class Error : std::uint8_t { EmptyName, NameTaken, NotNamed, OutOfOrder };

    /// Names `object` as `name` from time `at`. Renames it if it already had another name.
    std::expected<core::ClaimId, Error> bind(core::ObjectId object, std::string_view name, core::PrincipalId by,
                                             core::Instant at);

    /// Removes `object`'s name from time `at`.
    std::expected<void, Error> unbind(core::ObjectId object, core::PrincipalId by, core::Instant at);

    /// The object called `name` at `t.valid_at`, as believed at `t.known_at`.
    [[nodiscard]] std::optional<core::ObjectId> resolve(std::string_view name, services::AsOf t) const;

    /// The name of `object` at `t.valid_at`, as believed at `t.known_at`.
    [[nodiscard]] std::optional<std::string> name_of(core::ObjectId object, services::AsOf t) const;

    [[nodiscard]] const services::ClaimLog& log() const noexcept { return log_; }

private:
    /// Appends a correction that ends the current binding of `object` at `at`.
    std::expected<void, Error> close(core::ObjectId object, core::PrincipalId by, core::Instant at);

    services::ClaimLog log_;
    std::map<core::ObjectId, core::ClaimId> current_;           ///< object -> its live name Claim
    std::map<std::string, core::ObjectId, std::less<>> taken_;  ///< live name -> object
    std::uint64_t next_id_{1};
};

}  // namespace aios::sim

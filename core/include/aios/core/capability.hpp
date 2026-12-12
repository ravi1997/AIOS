#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "aios/core/id.hpp"

namespace aios::core {

/// Rights a capability grants over its target. A bitmask so attenuation is a subset test.
enum class Rights : std::uint32_t {
    None = 0,
    Read = 1U << 0U,
    Write = 1U << 1U,
    Create = 1U << 2U,
    Delete = 1U << 3U,
    Send = 1U << 4U,    ///< Data leaves this principal (mail, network).
    Export = 1U << 5U,  ///< Data leaves the machine.
    Delegate = 1U << 6U,
};

constexpr Rights operator|(Rights a, Rights b) noexcept {
    return static_cast<Rights>(static_cast<std::uint32_t>(a) | static_cast<std::uint32_t>(b));
}
constexpr Rights operator&(Rights a, Rights b) noexcept {
    return static_cast<Rights>(static_cast<std::uint32_t>(a) & static_cast<std::uint32_t>(b));
}
/// True when every right in `need` is present in `have`.
constexpr bool includes(Rights have, Rights need) noexcept {
    return (have & need) == need;
}

/// Unforgeable, attenuable reference to an object, rooted in a delegating principal.
///
/// In the simulator unforgeability is by convention (only CapTable mints). In the kernel it is
/// enforced by the capability table living outside the holder's address space.
/// TODO(phase-zero): revocation and the delegation chain are not modelled yet.
struct Cap {
    CapId id;
    ObjectId target;
    Rights rights{Rights::None};
    PrincipalId delegated_by;

    /// A copy with fewer rights. Returns nullopt if `subset` would add rights.
    [[nodiscard]] std::optional<Cap> attenuate(Rights subset, CapId new_id) const {
        if (!includes(rights, subset)) {
            return std::nullopt;
        }
        return Cap{new_id, target, subset, delegated_by};
    }

    bool operator==(const Cap&) const = default;
};

/// The capabilities a principal delegated to one Goal or Step.
/// TODO(roadmap M1): fixed-capacity storage so the Governor never allocates.
class CapSet {
public:
    CapSet() = default;
    explicit CapSet(std::vector<Cap> caps) : caps_(std::move(caps)) {}

    void add(Cap cap) { caps_.push_back(cap); }

    /// True when some capability in the set grants `need` over `target`.
    [[nodiscard]] bool grants(ObjectId target, Rights need) const {
        return std::ranges::any_of(caps_, [&](const Cap& c) { return c.target == target && includes(c.rights, need); });
    }

    [[nodiscard]] const std::vector<Cap>& caps() const noexcept { return caps_; }

private:
    std::vector<Cap> caps_;
};

}  // namespace aios::core

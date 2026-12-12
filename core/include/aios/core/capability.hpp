#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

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
///
/// Fixed capacity, no heap: the Governor checks authority without allocating, and the same
/// type works in the freestanding kernel.
class CapSet {
public:
    static constexpr std::size_t kCapacity = 32;

    constexpr CapSet() = default;

    /// Adds a capability. Returns false (and changes nothing) when the set is full.
    constexpr bool add(const Cap& cap) noexcept {
        if (size_ == kCapacity) {
            return false;
        }
        caps_[size_++] = cap;
        return true;
    }

    /// True when some capability in the set grants `need` over `target`.
    [[nodiscard]] constexpr bool grants(ObjectId target, Rights need) const noexcept {
        return std::ranges::any_of(caps(),
                                   [&](const Cap& c) { return c.target == target && includes(c.rights, need); });
    }

    [[nodiscard]] constexpr std::span<const Cap> caps() const noexcept { return {caps_.data(), size_}; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
    [[nodiscard]] constexpr bool full() const noexcept { return size_ == kCapacity; }

private:
    std::array<Cap, kCapacity> caps_{};
    std::size_t size_{0};
};

}  // namespace aios::core

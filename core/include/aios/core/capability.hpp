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

class CapTable;

/// Unforgeable, attenuable reference to an object, rooted in a delegating principal.
///
/// Only a CapTable issues live capabilities: it stamps each one with its own identity, which
/// no other code can set. A Cap built from its public fields alone is a counterfeit and is
/// never live, even when every field matches a minted entry. Attenuation goes through
/// CapTable::derive. In the kernel the table also lives outside the holder's address space.
struct Cap {
    // Plain fields on purpose: holders may read them, and altering one makes the Cap not live.
    // NOLINTBEGIN(cppcoreguidelines-non-private-member-variables-in-classes,misc-non-private-member-variables-in-classes)
    CapId id;
    ObjectId target;
    Rights rights{Rights::None};
    PrincipalId delegated_by;  ///< The principal at the root of the delegation chain.
    PrincipalId holder;        ///< Who acts with it: the root, or the domain it was derived for.
    // NOLINTEND(cppcoreguidelines-non-private-member-variables-in-classes,misc-non-private-member-variables-in-classes)

    constexpr Cap() = default;
    constexpr Cap(CapId id_, ObjectId target_, Rights rights_, PrincipalId delegated_by_) noexcept
        : Cap(id_, target_, rights_, delegated_by_, delegated_by_) {}
    constexpr Cap(CapId id_, ObjectId target_, Rights rights_, PrincipalId delegated_by_, PrincipalId holder_) noexcept
        : id(id_), target(target_), rights(rights_), delegated_by(delegated_by_), holder(holder_) {}

    bool operator==(const Cap&) const = default;

private:
    friend class CapTable;
    const CapTable* issuer_{nullptr};  ///< Set only by the table that minted this capability.
};

/// The capabilities a principal delegated to one Goal or Step.
///
/// Fixed capacity, no heap: the Governor checks authority without allocating, and the same
/// type works in the freestanding kernel.
class CapSet {
public:
    static constexpr std::size_t kCapacity = 32;

    constexpr CapSet() = default;
    /// A set held by `domain`. The Governor names the domain in the audit when no capability in
    /// the set is vouched for by the CapTable (an empty set, or only counterfeits).
    explicit constexpr CapSet(PrincipalId domain) noexcept : domain_(domain) {}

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
    [[nodiscard]] constexpr PrincipalId domain() const noexcept { return domain_; }

private:
    PrincipalId domain_{};  // the boot root unless given
    std::array<Cap, kCapacity> caps_{};
    std::size_t size_{0};
};

}  // namespace aios::core

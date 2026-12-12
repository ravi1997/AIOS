#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "aios/core/capability.hpp"
#include "aios/core/id.hpp"

namespace aios::core {

/// The authority of record for capabilities: every live Cap was minted here, either as a root
/// held by a principal (a user, or the boot root) or derived from a live parent by attenuation.
/// Revoking a capability revokes everything derived from it and frees their slots for reuse.
/// A CapId carries its slot's generation, so a handle to a freed slot never names the slot's
/// next occupant (M1.8).
///
/// Fixed capacity, no heap, so the same table can live in the kernel (M6.7).
class CapTable {
public:
    static constexpr std::size_t kCapacity = 1024;
    /// The principal that holds authority at boot, before any user exists.
    static constexpr PrincipalId kBootRoot{0};

    CapTable() = default;
    // The table is the authority of record: a copy could fork it, and assigning a saved copy
    // back would undo revocations, so it can be neither copied nor moved.
    CapTable(const CapTable&) = delete;
    CapTable& operator=(const CapTable&) = delete;
    CapTable(CapTable&&) = delete;
    CapTable& operator=(CapTable&&) = delete;
    ~CapTable() = default;

    /// A new root capability held by `root`. Nullopt when the table is full.
    std::optional<Cap> mint_root(PrincipalId root, ObjectId target, Rights rights) noexcept;

    /// A child of `parent` with a subset of its rights. The parent must be live and carry
    /// Rights::Delegate. The child keeps the parent's root principal; it is held by `holder`
    /// (for example an agent's domain), or by the parent's holder when none is given.
    std::optional<Cap> derive(const Cap& parent, Rights subset,
                              std::optional<PrincipalId> holder = std::nullopt) noexcept;

    /// Revokes `id` and, through the parent links, every capability derived from it. Their
    /// slots are freed at once; a stale or unknown id changes nothing.
    void revoke(CapId id) noexcept;

    /// True when `cap` was issued by this table exactly as given and neither it nor any ancestor is revoked.
    [[nodiscard]] bool live(const Cap& cap) const noexcept;

    /// The principal at the root of `cap`'s delegation chain, if `cap` is live.
    [[nodiscard]] std::optional<PrincipalId> root_of(const Cap& cap) const noexcept;

    /// Who holds `cap`, by this table's own record, when `cap` was issued here exactly as given
    /// (revoked or not, until its slot is reused). Nullopt for a counterfeit, so a forged holder is never trusted.
    [[nodiscard]] std::optional<PrincipalId> holder_of(const Cap& cap) const noexcept;

    /// How many more capabilities can be minted or derived now.
    [[nodiscard]] std::size_t available() const noexcept { return (kCapacity - size_) + free_count_; }

private:
    static constexpr std::size_t kNoParent = kCapacity;

    struct Entry {
        Cap cap;
        std::size_t parent{kNoParent};
        std::uint32_t generation{0};
        bool revoked{false};
    };

    [[nodiscard]] std::optional<std::size_t> index_of(CapId id) const noexcept;
    std::optional<Cap> add(Cap cap, std::size_t parent) noexcept;
    void release(std::size_t slot) noexcept;

    std::array<Entry, kCapacity> entries_{};
    std::size_t size_{0};  ///< Slots ever used; [size_, kCapacity) were never touched.
    std::array<std::size_t, kCapacity> free_{};
    std::size_t free_count_{0};
};

}  // namespace aios::core

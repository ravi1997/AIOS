#include "aios/core/cap_table.hpp"

#include <cstdint>

namespace aios::core {

namespace {
// A CapId is (generation << 32) | (slot + 1); 0 is never valid.
constexpr std::uint64_t kSlotMask = 0xFFFF'FFFFULL;
constexpr CapId make_id(std::size_t slot, std::uint32_t generation) noexcept {
    return CapId{(std::uint64_t{generation} << 32U) | (std::uint64_t{slot} + 1)};
}
}  // namespace

std::optional<std::size_t> CapTable::index_of(CapId id) const noexcept {
    const std::uint64_t low = id.v & kSlotMask;
    if (low == 0 || low > size_) {
        return std::nullopt;
    }
    const std::size_t slot = low - 1;
    if (entries_[slot].generation != static_cast<std::uint32_t>(id.v >> 32U)) {
        return std::nullopt;  // a handle to an earlier occupant of this slot
    }
    return slot;
}

std::optional<Cap> CapTable::add(Cap cap, std::size_t parent) noexcept {
    std::size_t slot = 0;
    std::uint32_t generation = 0;
    if (free_count_ > 0) {
        slot = free_[--free_count_];
        generation = entries_[slot].generation + 1;
    } else if (size_ < kCapacity) {
        slot = size_++;
    } else {
        return std::nullopt;
    }
    cap.id = make_id(slot, generation);
    cap.issuer_ = this;
    entries_[slot] = Entry{cap, parent, generation, false};
    return cap;
}

void CapTable::release(std::size_t slot) noexcept {
    entries_[slot].revoked = true;
    // A slot whose generation would wrap is retired for good rather than risk an old handle
    // matching again.
    if (entries_[slot].generation != UINT32_MAX) {
        free_[free_count_++] = slot;
    }
}

std::optional<Cap> CapTable::mint_root(PrincipalId root, ObjectId target, Rights rights) noexcept {
    return add(Cap{CapId{}, target, rights, root}, kNoParent);
}

std::optional<Cap> CapTable::derive(const Cap& parent, Rights subset, std::optional<PrincipalId> holder) noexcept {
    const auto parent_index = index_of(parent.id);
    if (!parent_index || !live(parent) || !includes(parent.rights, Rights::Delegate) ||
        !includes(parent.rights, subset)) {
        return std::nullopt;
    }
    return add(Cap{CapId{}, parent.target, subset, parent.delegated_by, holder.value_or(parent.holder)}, *parent_index);
}

void CapTable::revoke(CapId id) noexcept {
    const auto i = index_of(id);
    if (!i || entries_[*i].revoked) {
        return;
    }
    release(*i);
    // Revoke the subtree eagerly, so no live entry ever has a freed ancestor and a reused slot
    // can never revive a descendant. Repeat until a pass revokes nothing (bounded by depth).
    for (bool changed = true; changed;) {
        changed = false;
        for (std::size_t j = 0; j < size_; ++j) {
            const Entry& e = entries_[j];
            if (!e.revoked && e.parent != kNoParent && entries_[e.parent].revoked) {
                release(j);
                changed = true;
            }
        }
    }
}

bool CapTable::live(const Cap& cap) const noexcept {
    auto i = index_of(cap.id);
    if (!i || cap.issuer_ != this || entries_[*i].cap != cap) {
        return false;  // counterfeit, from another table, or altered after minting
    }
    // Revocation is eager (see revoke), so an entry's own flag covers its whole chain.
    return !entries_[*i].revoked;
}

std::optional<PrincipalId> CapTable::holder_of(const Cap& cap) const noexcept {
    const auto i = index_of(cap.id);
    if (!i || cap.issuer_ != this || entries_[*i].cap != cap) {
        return std::nullopt;
    }
    return entries_[*i].cap.holder;
}

std::optional<PrincipalId> CapTable::root_of(const Cap& cap) const noexcept {
    if (!live(cap)) {
        return std::nullopt;
    }
    return cap.delegated_by;
}

}  // namespace aios::core

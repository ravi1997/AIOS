#include "aios/core/cap_table.hpp"

namespace aios::core {

std::optional<std::size_t> CapTable::index_of(CapId id) const noexcept {
    // CapIds are 1-based table indices; 0 is never valid.
    if (id.v == 0 || id.v > size_) {
        return std::nullopt;
    }
    return id.v - 1;
}

std::optional<Cap> CapTable::add(Cap cap, std::size_t parent) noexcept {
    if (size_ == kCapacity) {
        return std::nullopt;
    }
    cap.id = CapId{size_ + 1};
    cap.issuer_ = this;
    entries_[size_] = Entry{cap, parent, false};
    ++size_;
    return cap;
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
    if (const auto i = index_of(id)) {
        entries_[*i].revoked = true;
    }
}

bool CapTable::live(const Cap& cap) const noexcept {
    auto i = index_of(cap.id);
    if (!i || cap.issuer_ != this || entries_[*i].cap != cap) {
        return false;  // counterfeit, from another table, or altered after minting
    }
    for (std::size_t at = *i; at != kNoParent; at = entries_[at].parent) {
        if (entries_[at].revoked) {
            return false;
        }
    }
    return true;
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

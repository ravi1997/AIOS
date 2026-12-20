#pragma once

// Kernel capability tables: the enforcement side of "capability means unforgeable authority".
// Every protection domain has a capability space (CSpace) of numbered handles. A handle means
// something only inside its own space, and only the kernel writes the tables, so a domain cannot
// forge authority; it can only use, attenuate or delegate what it was given.
//
// Every capability except a root remembers its parent, forming a derivation tree across spaces
// (seL4's CDT). revoke() removes all descendants of a capability, wherever they were delegated.
// Storage is fixed at compile time: no operation allocates, and every failure is a CapError.
// Handles and slots are always the lowest free ones, so the tables evolve deterministically.
// Every public operation takes the tables' own lock, so any CPU may call them without the big
// kernel lock (never from an interrupt handler, which would wait for itself).
//
// core::Cap is the governance-level description the Governor reasons about; these tables are what
// the kernel checks on every system call. TODO(roadmap M7.1): bind Governor decisions to kernel caps.

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <utility>

#include "aios/kernel/sync/ticket_lock.hpp"

namespace aios::kernel::cap {

enum class KRights : std::uint32_t {
    None = 0,
    Read = 1U << 0,
    Write = 1U << 1,
    Execute = 1U << 2,
    Send = 1U << 3,
    Receive = 1U << 4,
    Delegate = 1U << 5,  ///< may hand a copy to another space
};

constexpr KRights operator|(KRights a, KRights b) noexcept {
    return static_cast<KRights>(std::to_underlying(a) | std::to_underlying(b));
}
constexpr KRights operator&(KRights a, KRights b) noexcept {
    return static_cast<KRights>(std::to_underlying(a) & std::to_underlying(b));
}
/// True when every right in `need` is in `have`.
constexpr bool includes(KRights have, KRights need) noexcept {
    return (have & need) == need;
}

/// Frame: a page of RAM (`id` = its physical address), e.g. a DMA buffer. DeviceFrame: a page of
/// device registers (MMIO), mapped uncached and never handed to the frame allocator.
enum class KObjectType : std::uint8_t { Frame, Endpoint, Domain, SchedContext, Irq, IoPort, DeviceFrame };

/// What a capability points at. `id` is the object's kernel-assigned identity (a physical address
/// for frames, an index for kernel objects).
struct KObject {
    KObjectType type = KObjectType::Frame;
    std::uint64_t id = 0;
    friend constexpr bool operator==(KObject, KObject) = default;
};

using SpaceId = std::uint16_t;
using CapHandle = std::uint32_t;

struct CapView {
    KObject object;
    KRights rights = KRights::None;
};

enum class CapError : std::uint8_t {
    InvalidSpace,
    InvalidHandle,
    InsufficientRights,
    WouldAmplify,
    SpaceFull,
    OutOfSlots,
};

template <std::size_t Slots, std::size_t Spaces, std::size_t HandlesPerSpace>
class CapTables {
    static_assert(Slots < std::numeric_limits<std::uint32_t>::max());
    static_assert(Spaces <= std::numeric_limits<SpaceId>::max());

public:
    CapTables() noexcept {
        for (auto& space : spaces_) {
            space.fill(kNone);
        }
    }

    /// Mints a root capability (no parent). Only the kernel calls this, at boot or when it creates
    /// a kernel object; it is not reachable from user mode.
    std::expected<CapHandle, CapError> create(SpaceId space, KObject object, KRights rights) noexcept {
        const sync::LockGuard guard(lock_);
        return insert(space, object, rights, kNone);
    }

    /// A copy in the same space with `subset` of the rights.
    std::expected<CapHandle, CapError> attenuate(SpaceId space, CapHandle handle, KRights subset) noexcept {
        const sync::LockGuard guard(lock_);
        auto src = slot_of(space, handle);
        if (!src) {
            return std::unexpected(src.error());
        }
        if (!includes(slots_[*src].rights, subset)) {
            return std::unexpected(CapError::WouldAmplify);
        }
        return insert(space, slots_[*src].object, subset, *src);
    }

    /// A copy in space `to` with `subset` of the rights. Needs Delegate on the source.
    std::expected<CapHandle, CapError> delegate(SpaceId from, CapHandle handle, SpaceId to, KRights subset) noexcept {
        const sync::LockGuard guard(lock_);
        auto src = slot_of(from, handle);
        if (!src) {
            return std::unexpected(src.error());
        }
        if (!includes(slots_[*src].rights, KRights::Delegate)) {
            return std::unexpected(CapError::InsufficientRights);
        }
        if (!includes(slots_[*src].rights, subset)) {
            return std::unexpected(CapError::WouldAmplify);
        }
        return insert(to, slots_[*src].object, subset, *src);
    }

    /// Removes every descendant of the capability, in any space. Returns how many were removed.
    std::expected<std::size_t, CapError> revoke(SpaceId space, CapHandle handle) noexcept {
        const sync::LockGuard guard(lock_);
        auto src = slot_of(space, handle);
        if (!src) {
            return std::unexpected(src.error());
        }
        return remove_descendants(*src);
    }

    /// Removes the capability and all its descendants.
    std::expected<void, CapError> remove(SpaceId space, CapHandle handle) noexcept {
        const sync::LockGuard guard(lock_);
        auto src = slot_of(space, handle);
        if (!src) {
            return std::unexpected(src.error());
        }
        remove_descendants(*src);
        release(*src);
        return {};
    }

    /// Removes every capability held in `space` and everything derived from them, wherever it was
    /// delegated; the capabilities they were derived from stay. Returns how many were removed.
    std::size_t clear_space(SpaceId space) noexcept {
        const sync::LockGuard guard(lock_);
        if (space >= Spaces) {
            return 0;
        }
        const std::size_t before = used_;
        for (CapHandle h = 0; h < HandlesPerSpace; ++h) {
            if (const std::uint32_t slot = spaces_[space][h]; slot != kNone) {
                remove_descendants(slot);
                release(slot);
            }
        }
        return before - used_;
    }

    /// The capability behind `handle` if it grants at least `need`.
    [[nodiscard]] std::expected<CapView, CapError> lookup(SpaceId space, CapHandle handle,
                                                          KRights need) const noexcept {
        const sync::LockGuard guard(lock_);
        auto src = slot_of(space, handle);
        if (!src) {
            return std::unexpected(src.error());
        }
        const Slot& s = slots_[*src];
        if (!includes(s.rights, need)) {
            return std::unexpected(CapError::InsufficientRights);
        }
        return CapView{.object = s.object, .rights = s.rights};
    }

    /// True while at least one capability, in any space, names `object`.
    [[nodiscard]] bool names(KObject object) const noexcept {
        const sync::LockGuard guard(lock_);
        for (const Slot& s : slots_) {
            if (s.used && s.object == object) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] std::size_t used_slots() const noexcept {
        const sync::LockGuard guard(lock_);
        return used_;
    }

private:
    static constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();

    struct Slot {
        KObject object;
        KRights rights = KRights::None;
        bool used = false;
        SpaceId space = 0;
        CapHandle handle = 0;
        std::uint32_t parent = kNone;
        std::uint32_t first_child = kNone;
        std::uint32_t prev_sibling = kNone;
        std::uint32_t next_sibling = kNone;
    };

    [[nodiscard]] std::expected<std::uint32_t, CapError> slot_of(SpaceId space, CapHandle handle) const noexcept {
        if (space >= Spaces) {
            return std::unexpected(CapError::InvalidSpace);
        }
        if (handle >= HandlesPerSpace || spaces_[space][handle] == kNone) {
            return std::unexpected(CapError::InvalidHandle);
        }
        return spaces_[space][handle];
    }

    std::expected<CapHandle, CapError> insert(SpaceId space, KObject object, KRights rights,
                                              std::uint32_t parent) noexcept {
        if (space >= Spaces) {
            return std::unexpected(CapError::InvalidSpace);
        }
        CapHandle handle = 0;
        while (handle < HandlesPerSpace && spaces_[space][handle] != kNone) {
            ++handle;
        }
        if (handle == HandlesPerSpace) {
            return std::unexpected(CapError::SpaceFull);
        }
        std::uint32_t index = 0;
        while (index < Slots && slots_[index].used) {
            ++index;
        }
        if (index == Slots) {
            return std::unexpected(CapError::OutOfSlots);
        }
        Slot& s = slots_[index];
        s = Slot{.object = object, .rights = rights, .used = true, .space = space, .handle = handle, .parent = parent};
        if (parent != kNone) {
            s.next_sibling = slots_[parent].first_child;
            if (s.next_sibling != kNone) {
                slots_[s.next_sibling].prev_sibling = index;
            }
            slots_[parent].first_child = index;
        }
        spaces_[space][handle] = index;
        ++used_;
        return handle;
    }

    /// Unlinks a slot with no children from its parent and frees it.
    void release(std::uint32_t index) noexcept {
        Slot& s = slots_[index];
        if (s.prev_sibling != kNone) {
            slots_[s.prev_sibling].next_sibling = s.next_sibling;
        } else if (s.parent != kNone) {
            slots_[s.parent].first_child = s.next_sibling;
        }
        if (s.next_sibling != kNone) {
            slots_[s.next_sibling].prev_sibling = s.prev_sibling;
        }
        spaces_[s.space][s.handle] = kNone;
        s = Slot{};
        --used_;
    }

    /// Iterative, so the depth of a delegation chain never touches the kernel stack, and linear in
    /// the subtree size: after releasing a leaf the walk resumes at its parent, not at the root.
    std::size_t remove_descendants(std::uint32_t root) noexcept {
        std::size_t removed = 0;
        std::uint32_t cur = root;
        for (;;) {
            if (const std::uint32_t child = slots_[cur].first_child; child != kNone) {
                cur = child;
                continue;
            }
            if (cur == root) {
                return removed;
            }
            const std::uint32_t parent = slots_[cur].parent;
            release(cur);
            ++removed;
            cur = parent;
        }
    }

    std::array<Slot, Slots> slots_{};
    std::array<std::array<std::uint32_t, HandlesPerSpace>, Spaces> spaces_{};
    std::size_t used_ = 0;
    mutable sync::TicketLock lock_;
};

}  // namespace aios::kernel::cap

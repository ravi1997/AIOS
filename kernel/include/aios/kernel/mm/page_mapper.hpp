#pragma once

// x86-64 4-level page tables. `Env` supplies frames for new tables and turns a table's physical
// address into a pointer (the kernel uses the HHDM; tests use a host buffer):
//   std::expected<PhysAddr, MmError> allocate_frame();
//   std::uint64_t* table(PhysAddr);
// Leaf permissions are exactly the flags given; intermediate tables are present and writable (and
// user-accessible if the leaf is), so the leaf alone decides access.

#include <cstdint>
#include <expected>
#include <utility>

#include "aios/kernel/mm/frame_allocator.hpp"

namespace aios::kernel::mm {

enum class PageFlags : std::uint64_t {
    None = 0,
    Writable = 1ULL << 1,
    User = 1ULL << 2,
    WriteThrough = 1ULL << 3,
    CacheDisable = 1ULL << 4,  // device memory (MMIO)
    Global = 1ULL << 8,
    Borrowed = 1ULL << 9,  // software bit: the frame belongs to a capability, not to this space
    NoExecute = 1ULL << 63,
};

constexpr PageFlags operator|(PageFlags a, PageFlags b) noexcept {
    return static_cast<PageFlags>(std::to_underlying(a) | std::to_underlying(b));
}

template <class Env>
class PageMapper {
public:
    static std::expected<PageMapper, MmError> create(Env env) {
        auto root = env.allocate_frame();
        if (!root) {
            return std::unexpected(root.error());
        }
        zero(env.table(*root));
        return PageMapper(std::move(env), *root);
    }

    /// Wraps existing tables rooted at `root` (for example, a space created earlier).
    static PageMapper adopt(Env env, PhysAddr root) { return PageMapper(std::move(env), root); }

    [[nodiscard]] PhysAddr root() const noexcept { return root_; }

    std::expected<void, MmError> map(std::uint64_t virt, PhysAddr phys, PageFlags flags) {
        return map_at(virt, phys, flags, 1, kPageSize);
    }

    std::expected<void, MmError> map_large(std::uint64_t virt, PhysAddr phys, PageFlags flags) {
        return map_at(virt, phys, flags, 2, kLargePageSize);
    }

    [[nodiscard]] std::expected<std::uint64_t, MmError> leaf_entry(std::uint64_t virt) {
        if (!canonical(virt)) {
            return std::unexpected(MmError::NonCanonical);
        }
        std::uint64_t* table = env_.table(root_);
        for (int level = 4; level >= 1; --level) {
            const std::uint64_t entry = table[index(virt, level)];
            if ((entry & kPresent) == 0) {
                return std::unexpected(MmError::NotMapped);
            }
            if (level == 1 || (level == 2 && (entry & kLarge) != 0)) {
                return entry;
            }
            table = env_.table(PhysAddr{entry & kAddrMask});
        }
        return std::unexpected(MmError::NotMapped);
    }

    /// Removes a 4 KiB mapping and returns the frame it pointed to. The caller flushes the TLB.
    /// Page-table frames are kept even when they become empty.
    std::expected<PhysAddr, MmError> unmap(std::uint64_t virt) {
        if (!canonical(virt)) {
            return std::unexpected(MmError::NonCanonical);
        }
        if (virt % kPageSize != 0) {
            return std::unexpected(MmError::Misaligned);
        }
        std::uint64_t* table = env_.table(root_);
        for (int level = 4; level > 1; --level) {
            const std::uint64_t entry = table[index(virt, level)];
            if ((entry & kPresent) == 0) {
                return std::unexpected(MmError::NotMapped);
            }
            if ((entry & kLarge) != 0) {
                return std::unexpected(MmError::Misaligned);  // inside a 2 MiB page
            }
            table = env_.table(PhysAddr{entry & kAddrMask});
        }
        std::uint64_t& leaf = table[index(virt, 1)];
        if ((leaf & kPresent) == 0) {
            return std::unexpected(MmError::NotMapped);
        }
        const PhysAddr old{leaf & kAddrMask};
        leaf = 0;
        return old;
    }

    /// True when user mode may read (and, if `write`, write) the byte at `virt`: every level is
    /// present and user-accessible, and writable too when asked. Used to vet syscall pointers.
    [[nodiscard]] bool user_accessible(std::uint64_t virt, bool write) {
        if (!canonical(virt)) {
            return false;
        }
        const std::uint64_t need = kPresent | kUser | (write ? kWritable : 0);
        std::uint64_t* table = env_.table(root_);
        for (int level = 4; level >= 1; --level) {
            const std::uint64_t entry = table[index(virt, level)];
            if ((entry & need) != need) {
                return false;
            }
            if (level == 1 || (level == 2 && (entry & kLarge) != 0)) {
                return true;
            }
            table = env_.table(PhysAddr{entry & kAddrMask});
        }
        return false;
    }

    /// Allocates a third-level table for every empty upper-half root entry, so the kernel half's
    /// root entries never change again and spaces that share them see later kernel mappings.
    std::expected<void, MmError> prebuild_upper_half() {
        std::uint64_t* root = env_.table(root_);
        for (int i = 256; i < 512; ++i) {
            if ((root[i] & kPresent) != 0) {
                continue;
            }
            auto frame = env_.allocate_frame();
            if (!frame) {
                return std::unexpected(frame.error());
            }
            zero(env_.table(*frame));
            root[i] = frame->value | kPresent | kWritable;
        }
        return {};
    }

    /// Points this space's upper half (root entries 256-511, the kernel) at `other`'s tables, so
    /// kernel mappings made later in those subtrees show up in both.
    void share_upper_half(PageMapper& other) {
        std::uint64_t* mine = env_.table(root_);
        const std::uint64_t* theirs = other.env_.table(other.root_);
        for (int i = 256; i < 512; ++i) {
            mine[i] = theirs[i];
        }
    }

    /// Unmaps the whole lower half (user space) and hands every frame it used, mapped pages and
    /// page tables alike, to `free`. Leaves marked Borrowed are unmapped but not freed: their frames
    /// belong to a capability (a DMA page, a device page), not to the space. The upper half, shared with the kernel, is
    /// left alone.
    template <class Free>
    void release_lower_half(Free&& free) {
        std::uint64_t* root = env_.table(root_);
        for (int i = 0; i < 256; ++i) {
            if ((root[i] & kPresent) != 0) {
                release_table(PhysAddr{root[i] & kAddrMask}, 3, free);
                root[i] = 0;
            }
        }
    }

    [[nodiscard]] std::expected<PhysAddr, MmError> translate(std::uint64_t virt) {
        return leaf_entry(virt).transform([virt](std::uint64_t entry) {
            const bool large = (entry & kLarge) != 0;
            const std::uint64_t offset_mask = (large ? kLargePageSize : kPageSize) - 1;
            return PhysAddr{(entry & kAddrMask & ~offset_mask) + (virt & offset_mask)};
        });
    }

private:
    static constexpr std::uint64_t kPresent = 1ULL << 0;
    static constexpr std::uint64_t kWritable = 1ULL << 1;
    static constexpr std::uint64_t kUser = 1ULL << 2;
    static constexpr std::uint64_t kLarge = 1ULL << 7;
    static constexpr auto kBorrowed = static_cast<std::uint64_t>(PageFlags::Borrowed);
    static constexpr std::uint64_t kAddrMask = 0x000ffffffffff000ULL;

    PageMapper(Env env, PhysAddr root) : env_(std::move(env)), root_(root) {}

    static void zero(std::uint64_t* table) noexcept {
        for (int i = 0; i < 512; ++i) {
            table[i] = 0;
        }
    }
    static constexpr std::uint64_t index(std::uint64_t virt, int level) noexcept {
        return (virt >> (12 + 9 * (level - 1))) & 511U;
    }
    // Depth is at most three below the root, so the recursion is bounded.
    template <class Free>
    void release_table(PhysAddr table_frame, int level, Free& free) {
        std::uint64_t* table = env_.table(table_frame);
        for (int i = 0; i < 512; ++i) {
            const std::uint64_t entry = table[i];
            if ((entry & kPresent) == 0) {
                continue;
            }
            const PhysAddr next{entry & kAddrMask};
            if (level == 1) {
                if ((entry & kBorrowed) == 0) {  // a borrowed frame belongs to its capability
                    free(next);
                }
            } else if (level == 2 && (entry & kLarge) != 0) {
                for (std::uint64_t off = 0; off < kLargePageSize; off += kPageSize) {
                    free(PhysAddr{next.value + off});
                }
            } else if ((entry & kLarge) == 0) {        // 1 GiB pages are never mapped in user space
                release_table(next, level - 1, free);  // NOLINT(misc-no-recursion)
            }
            table[i] = 0;
        }
        free(table_frame);
    }

    static constexpr bool canonical(std::uint64_t virt) noexcept {
        const std::uint64_t top = virt >> 47;
        return top == 0 || top == 0x1ffff;
    }

    std::expected<void, MmError> map_at(std::uint64_t virt, PhysAddr phys, PageFlags flags, int leaf_level,
                                        std::uint64_t size) {
        if (!canonical(virt)) {
            return std::unexpected(MmError::NonCanonical);
        }
        if (virt % size != 0 || phys.value % size != 0) {
            return std::unexpected(MmError::Misaligned);
        }
        if ((phys.value & ~kAddrMask) != 0) {
            return std::unexpected(MmError::OutOfRange);  // would spill into the flag bits
        }
        const std::uint64_t bits = std::to_underlying(flags);
        std::uint64_t* table = env_.table(root_);
        for (int level = 4; level > leaf_level; --level) {
            std::uint64_t& entry = table[index(virt, level)];
            if ((entry & kPresent) == 0) {
                auto frame = env_.allocate_frame();
                if (!frame) {
                    return std::unexpected(frame.error());
                }
                zero(env_.table(*frame));
                entry = frame->value | kPresent | kWritable;
            } else if ((entry & kLarge) != 0) {
                return std::unexpected(MmError::AlreadyMapped);
            }
            entry |= bits & kUser;
            table = env_.table(PhysAddr{entry & kAddrMask});
        }
        std::uint64_t& leaf = table[index(virt, leaf_level)];
        if ((leaf & kPresent) != 0) {
            return std::unexpected(MmError::AlreadyMapped);
        }
        leaf = phys.value | bits | kPresent | (leaf_level == 2 ? kLarge : 0);
        return {};
    }

    Env env_;
    PhysAddr root_;
};

}  // namespace aios::kernel::mm

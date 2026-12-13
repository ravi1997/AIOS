#pragma once

// Physical frame allocator: one bit per 4 KiB frame in each of three bitmaps (in use, reserved,
// handed out by allocate()), so free() only takes back what allocate() gave and add_free() never
// releases a reserved frame. Lowest free frame first, so the
// allocation order depends only on the sequence of calls (replay needs that). Frame 0 is never handed
// out, so a zero physical address always means "none". It carries its own lock, so any CPU may
// call it without the big kernel lock; the kernel never calls it from an interrupt handler, so the
// lock is never wanted twice on one CPU. Header-only and hardware-free, so it is unit-tested
// hosted (kernel/tests) and used unchanged in the kernel.

#include <algorithm>
#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "aios/kernel/sync/ticket_lock.hpp"

namespace aios::kernel::mm {

inline constexpr std::uint64_t kPageSize = 4096;
inline constexpr std::uint64_t kLargePageSize = 512 * kPageSize;

struct PhysAddr {
    std::uint64_t value = 0;
    friend constexpr auto operator<=>(PhysAddr, PhysAddr) = default;
};

/// A physical range [base, base + length).
struct Region {
    std::uint64_t base = 0;
    std::uint64_t length = 0;
};

enum class MmError : std::uint8_t {
    OutOfMemory,
    NotAllocated,
    Misaligned,
    OutOfRange,
    NotMapped,
    AlreadyMapped,
    NonCanonical,
};

class FrameAllocator {
public:
    /// Words of storage the constructor needs for `frames` frames (three bitmaps).
    static constexpr std::size_t words_for(std::uint64_t frames) noexcept { return 3 * ((frames + 63) / 64); }

    /// Every frame starts in use; add_free() releases what the firmware says is usable.
    FrameAllocator(std::span<std::uint64_t> storage, std::uint64_t frame_count) noexcept
        : bitmap_(storage.first(storage.size() / 3)),
          reserved_(storage.subspan(storage.size() / 3, storage.size() / 3)),
          allocated_(storage.subspan(2 * (storage.size() / 3), storage.size() / 3)),
          frames_(std::min<std::uint64_t>(frame_count, (storage.size() / 3) * 64)) {
        std::ranges::fill(bitmap_, ~std::uint64_t{0});
        std::ranges::fill(reserved_, std::uint64_t{0});
        std::ranges::fill(allocated_, std::uint64_t{0});
    }

    /// Frees every whole frame inside `r`, except frame 0 and frames past the end of the bitmap.
    void add_free(Region r) noexcept {
        const sync::LockGuard guard(lock_);
        const std::uint64_t first = std::max<std::uint64_t>(div_up(r.base), 1);
        const std::uint64_t last = std::min(end_of(r) / kPageSize, frames_);
        for (std::uint64_t f = first; f < last; ++f) {
            if (used(f) && !test(reserved_, f) && !test(allocated_, f)) {
                set(f, false);
                ++free_;
            }
        }
        hint_ = 0;
    }

    /// Marks every frame that overlaps `r` as in use (kernel image, the bitmap itself, ...).
    void reserve(Region r) noexcept {
        const sync::LockGuard guard(lock_);
        const std::uint64_t first = r.base / kPageSize;
        const std::uint64_t last = std::min(div_up(end_of(r)), frames_);
        for (std::uint64_t f = first; f < last; ++f) {
            put(reserved_, f, true);
            if (!used(f)) {
                set(f, true);
                --free_;
            }
        }
    }

    [[nodiscard]] std::expected<PhysAddr, MmError> allocate() noexcept {
        const sync::LockGuard guard(lock_);
        for (std::size_t w = hint_; w < bitmap_.size(); ++w) {
            if (bitmap_[w] == ~std::uint64_t{0}) {
                continue;
            }
            const auto bit = static_cast<std::uint64_t>(std::countr_one(bitmap_[w]));
            const std::uint64_t frame = w * 64 + bit;
            if (frame >= frames_) {
                break;
            }
            set(frame, true);
            put(allocated_, frame, true);
            --free_;
            hint_ = w;
            return PhysAddr{frame * kPageSize};
        }
        return std::unexpected(MmError::OutOfMemory);
    }

    [[nodiscard]] std::expected<void, MmError> free(PhysAddr addr) noexcept {
        const sync::LockGuard guard(lock_);
        if (addr.value % kPageSize != 0) {
            return std::unexpected(MmError::Misaligned);
        }
        const std::uint64_t frame = addr.value / kPageSize;
        if (frame == 0 || frame >= frames_) {
            return std::unexpected(MmError::OutOfRange);
        }
        if (!test(allocated_, frame)) {
            return std::unexpected(MmError::NotAllocated);
        }
        put(allocated_, frame, false);
        if (test(reserved_, frame)) {
            return {};  // reserved after it was handed out: it stays in use
        }
        set(frame, false);
        ++free_;
        hint_ = std::min<std::size_t>(hint_, frame / 64);
        return {};
    }

    [[nodiscard]] std::uint64_t free_frames() const noexcept {
        const sync::LockGuard guard(lock_);
        return free_;
    }
    [[nodiscard]] std::uint64_t frame_count() const noexcept { return frames_; }

private:
    static constexpr std::uint64_t div_up(std::uint64_t v) noexcept {
        return v / kPageSize + (v % kPageSize != 0 ? 1 : 0);
    }
    static constexpr std::uint64_t end_of(Region r) noexcept {
        return r.length > ~std::uint64_t{0} - r.base ? ~std::uint64_t{0} : r.base + r.length;
    }
    static bool test(std::span<const std::uint64_t> map, std::uint64_t f) noexcept {
        return ((map[f / 64] >> (f % 64)) & 1U) != 0;
    }
    static void put(std::span<std::uint64_t> map, std::uint64_t f, bool on) noexcept {
        const std::uint64_t mask = std::uint64_t{1} << (f % 64);
        map[f / 64] = on ? (map[f / 64] | mask) : (map[f / 64] & ~mask);
    }
    [[nodiscard]] bool used(std::uint64_t f) const noexcept { return test(bitmap_, f); }
    void set(std::uint64_t f, bool in_use) noexcept { put(bitmap_, f, in_use); }

    std::span<std::uint64_t> bitmap_;     // 1 = not available to allocate()
    std::span<std::uint64_t> reserved_;   // 1 = reserve() covered it
    std::span<std::uint64_t> allocated_;  // 1 = allocate() handed it out
    std::uint64_t frames_;
    std::uint64_t free_ = 0;
    std::size_t hint_ = 0;  // no free frame lives in a word below this one
    mutable sync::TicketLock lock_;
};

}  // namespace aios::kernel::mm

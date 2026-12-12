#pragma once

// Physical frame allocator: one bit per 4 KiB frame, 1 = in use. Lowest free frame first, so the
// allocation order depends only on the sequence of calls (replay needs that). Frame 0 is never handed
// out, so a zero physical address always means "none". Header-only and hardware-free, so it is
// unit-tested hosted (kernel/tests) and used unchanged in the kernel.

#include <algorithm>
#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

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
    static constexpr std::size_t words_for(std::uint64_t frames) noexcept { return (frames + 63) / 64; }

    /// Every frame starts in use; add_free() releases what the firmware says is usable.
    FrameAllocator(std::span<std::uint64_t> bitmap, std::uint64_t frame_count) noexcept
        : bitmap_(bitmap), frames_(std::min<std::uint64_t>(frame_count, bitmap.size() * 64)) {
        std::ranges::fill(bitmap_, ~std::uint64_t{0});
    }

    /// Frees every whole frame inside `r`, except frame 0 and frames past the end of the bitmap.
    void add_free(Region r) noexcept {
        const std::uint64_t first = std::max<std::uint64_t>(div_up(r.base), 1);
        const std::uint64_t last = std::min(end_of(r) / kPageSize, frames_);
        for (std::uint64_t f = first; f < last; ++f) {
            if (used(f)) {
                set(f, false);
                ++free_;
            }
        }
        hint_ = 0;
    }

    /// Marks every frame that overlaps `r` as in use (kernel image, the bitmap itself, ...).
    void reserve(Region r) noexcept {
        const std::uint64_t first = r.base / kPageSize;
        const std::uint64_t last = std::min(div_up(end_of(r)), frames_);
        for (std::uint64_t f = first; f < last; ++f) {
            if (!used(f)) {
                set(f, true);
                --free_;
            }
        }
    }

    [[nodiscard]] std::expected<PhysAddr, MmError> allocate() noexcept {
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
            --free_;
            hint_ = w;
            return PhysAddr{frame * kPageSize};
        }
        return std::unexpected(MmError::OutOfMemory);
    }

    [[nodiscard]] std::expected<void, MmError> free(PhysAddr addr) noexcept {
        if (addr.value % kPageSize != 0) {
            return std::unexpected(MmError::Misaligned);
        }
        const std::uint64_t frame = addr.value / kPageSize;
        if (frame == 0 || frame >= frames_) {
            return std::unexpected(MmError::OutOfRange);
        }
        if (!used(frame)) {
            return std::unexpected(MmError::NotAllocated);
        }
        set(frame, false);
        ++free_;
        hint_ = std::min<std::size_t>(hint_, frame / 64);
        return {};
    }

    [[nodiscard]] std::uint64_t free_frames() const noexcept { return free_; }
    [[nodiscard]] std::uint64_t frame_count() const noexcept { return frames_; }

private:
    static constexpr std::uint64_t div_up(std::uint64_t v) noexcept {
        return v / kPageSize + (v % kPageSize != 0 ? 1 : 0);
    }
    static constexpr std::uint64_t end_of(Region r) noexcept {
        return r.length > ~std::uint64_t{0} - r.base ? ~std::uint64_t{0} : r.base + r.length;
    }
    [[nodiscard]] bool used(std::uint64_t f) const noexcept { return ((bitmap_[f / 64] >> (f % 64)) & 1U) != 0; }
    void set(std::uint64_t f, bool in_use) noexcept {
        const std::uint64_t mask = std::uint64_t{1} << (f % 64);
        bitmap_[f / 64] = in_use ? (bitmap_[f / 64] | mask) : (bitmap_[f / 64] & ~mask);
    }

    std::span<std::uint64_t> bitmap_;
    std::uint64_t frames_;
    std::uint64_t free_ = 0;
    std::size_t hint_ = 0;  // no free frame lives in a word below this one
};

}  // namespace aios::kernel::mm

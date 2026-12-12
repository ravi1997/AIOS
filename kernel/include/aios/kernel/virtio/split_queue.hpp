#pragma once

// The driver side of a virtio 1.x split virtqueue: a descriptor table, the available ring the
// driver publishes requests on, and the used ring the device returns them on. Free descriptors
// are handed out in a fixed order, so the same requests always use the same descriptors.
// The used ring is written by the device and is not trusted: a completion that names a descriptor
// not in flight is reported, never followed. Header-only and hosted-tested; the rings can live in
// any memory the device can reach (a DMA page in a driver domain, a struct in tests).

#include <array>
#include <cstdint>
#include <expected>
#include <span>

namespace aios::kernel::virtio {

inline constexpr std::uint16_t kDescNext = 1;
inline constexpr std::uint16_t kDescWrite = 2;  // the device writes this buffer

struct Descriptor {
    std::uint64_t addr = 0;
    std::uint32_t len = 0;
    std::uint16_t flags = 0;
    std::uint16_t next = 0;
};
static_assert(sizeof(Descriptor) == 16);

template <std::uint16_t N>
struct AvailRing {
    std::uint16_t flags = 0;
    std::uint16_t idx = 0;
    std::array<std::uint16_t, N> ring{};
    std::uint16_t used_event = 0;
};

struct UsedElem {
    std::uint32_t id = 0;
    std::uint32_t len = 0;
};

template <std::uint16_t N>
struct UsedRing {
    std::uint16_t flags = 0;
    std::uint16_t idx = 0;
    std::array<UsedElem, N> ring{};
    std::uint16_t avail_event = 0;
};

/// One buffer of a request: a device address and length.
struct Buffer {
    std::uint64_t addr = 0;
    std::uint32_t len = 0;
    bool device_writes = false;
};

struct Completion {
    std::uint16_t head = 0;  ///< what submit() returned
    std::uint32_t len = 0;   ///< bytes the device wrote
};

enum class QueueError : std::uint8_t {
    Empty,          ///< a request needs at least one buffer
    Full,           ///< not enough free descriptors
    NothingUsed,    ///< no completion waiting
    BadCompletion,  ///< the device named a descriptor that is not a request in flight
};

template <std::uint16_t N>
class SplitQueue {
    static_assert(N > 0 && (N & (N - 1)) == 0 && N <= 32768, "virtqueue sizes are powers of two");

public:
    SplitQueue(Descriptor* desc, AvailRing<N>* avail, UsedRing<N>* used) noexcept
        : desc_(desc), avail_(avail), used_(used) {
        for (std::uint16_t i = 0; i < N; ++i) {
            desc_[i].next = static_cast<std::uint16_t>(i + 1);
        }
    }

    /// Publishes `chain` as one request. Returns its head descriptor, the id its completion carries.
    std::expected<std::uint16_t, QueueError> submit(std::span<const Buffer> chain) noexcept {
        if (chain.empty()) {
            return std::unexpected(QueueError::Empty);
        }
        if (chain.size() > free_) {
            return std::unexpected(QueueError::Full);
        }
        const std::uint16_t head = free_head_;
        std::uint16_t at = head;
        for (std::size_t i = 0; i < chain.size(); ++i) {
            Descriptor& d = desc_[at];
            const std::uint16_t next = d.next;
            const bool last = i + 1 == chain.size();
            d.addr = chain[i].addr;
            d.len = chain[i].len;
            d.flags = static_cast<std::uint16_t>((last ? 0 : kDescNext) | (chain[i].device_writes ? kDescWrite : 0));
            if (last) {
                free_head_ = next;
            } else {
                at = next;
            }
        }
        free_ = static_cast<std::uint16_t>(free_ - chain.size());
        chain_len_[head] = static_cast<std::uint16_t>(chain.size());
        avail_->ring[avail_idx_ % N] = head;
        avail_idx_ = static_cast<std::uint16_t>(avail_idx_ + 1);
        __atomic_store_n(&avail_->idx, avail_idx_, __ATOMIC_RELEASE);  // ring entry before index
        return head;
    }

    /// The next completed request, its descriptors back on the free list.
    std::expected<Completion, QueueError> poll() noexcept {
        if (__atomic_load_n(&used_->idx, __ATOMIC_ACQUIRE) == last_used_) {
            return std::unexpected(QueueError::NothingUsed);
        }
        const UsedElem e = used_->ring[last_used_ % N];
        last_used_ = static_cast<std::uint16_t>(last_used_ + 1);
        if (e.id >= N || chain_len_[e.id] == 0) {
            return std::unexpected(QueueError::BadCompletion);
        }
        const auto head = static_cast<std::uint16_t>(e.id);
        std::uint16_t tail = head;
        for (std::uint16_t i = 1; i < chain_len_[head]; ++i) {
            tail = desc_[tail].next;
        }
        desc_[tail].next = free_head_;
        free_head_ = head;
        free_ = static_cast<std::uint16_t>(free_ + chain_len_[head]);
        chain_len_[head] = 0;
        return Completion{.head = head, .len = e.len};
    }

    [[nodiscard]] std::uint16_t free_descriptors() const noexcept { return free_; }

private:
    Descriptor* desc_;
    AvailRing<N>* avail_;
    UsedRing<N>* used_;
    std::array<std::uint16_t, N> chain_len_{};  // nonzero only for heads in flight
    std::uint16_t free_head_ = 0;
    std::uint16_t free_ = N;
    std::uint16_t avail_idx_ = 0;
    std::uint16_t last_used_ = 0;
};

}  // namespace aios::kernel::virtio

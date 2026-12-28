#pragma once

#include <cstdint>
#include <optional>
#include <span>

#include "aios/kernel/virtio/split_queue.hpp"

namespace aios::kernel::virtio {

enum class ReadResult : std::uint8_t { Pending, Ok, DeviceError };

// virtio-blk request types (virtio 1.x, 5.2.6).
inline constexpr std::uint32_t kBlockRead = 0;
inline constexpr std::uint32_t kBlockWrite = 1;
inline constexpr std::uint32_t kBlockFlush = 4;

/// Bytes the device writes for a request: a read fills the sector and the status byte; a write or
/// flush writes only the status byte.
inline constexpr std::uint32_t kSectorAndStatus = 512 + 1;
inline constexpr std::uint32_t kStatusOnly = 1;

// Device feature bits in the first 32 (virtio 1.x, 5.2.3).
inline constexpr std::uint32_t kBlockFeatureReadOnly = 1U << 5;
inline constexpr std::uint32_t kBlockFeatureFlush = 1U << 9;

struct BlockFeatures {
    std::uint32_t driver = 0;  ///< the bits the driver writes back
    bool read_only = false;    ///< the driver must not write
    bool flush = false;        ///< flush requests reach stable storage
};

/// The low feature word the driver accepts: read-only and flush, when offered, and nothing else.
constexpr BlockFeatures negotiate_block_features(std::uint32_t device) noexcept {
    const std::uint32_t driver = device & (kBlockFeatureReadOnly | kBlockFeatureFlush);
    return {.driver = driver,
            .read_only = (driver & kBlockFeatureReadOnly) != 0,
            .flush = (driver & kBlockFeatureFlush) != 0};
}

/// One outstanding sector request (read, write or flush) using shared DMA request, data and status buffers. When the
/// device completion is untrustworthy or a request is abandoned, do not allow another submit
/// until a future device reset/drain implementation can recover the queue.
template <std::uint16_t N>
class SingleSectorRead {
public:
    explicit SingleSectorRead(SplitQueue<N>& queue) noexcept : queue_(&queue) {}

    [[nodiscard]] bool ready() const noexcept { return !poisoned_ && !head_.has_value(); }

    /// `device_bytes` is what a complete success writes: kSectorAndStatus for a read, kStatusOnly for
    /// a write or flush.
    bool submit(std::span<const Buffer> buffers, std::uint32_t device_bytes = kSectorAndStatus) noexcept {
        if (!ready()) {
            return false;
        }
        const auto submitted = queue_->submit(buffers);
        if (!submitted) {
            abandon();
            return false;
        }
        head_ = *submitted;
        expected_ = device_bytes;
        return true;
    }

    void abandon() noexcept {
        poisoned_ = true;
        head_.reset();
    }

    template <class ReadStatus>
    ReadResult poll(ReadStatus status) noexcept {
        if (!head_ || poisoned_) {
            return ReadResult::DeviceError;
        }
        const auto completion = queue_->poll();
        if (!completion) {
            if (completion.error() == QueueError::NothingUsed) {
                return ReadResult::Pending;
            }
            abandon();
            return ReadResult::DeviceError;
        }
        // A valid completion of another request does not relinquish this request's buffers.
        if (completion->head != *head_) {
            abandon();
            return ReadResult::DeviceError;
        }
        head_.reset();
        if (completion->len == 0 || completion->len > expected_) {
            abandon();
            return ReadResult::DeviceError;
        }
        if (status() != 0) {
            return ReadResult::DeviceError;  // completed error: no data published, may retry
        }
        if (completion->len != expected_) {
            abandon();  // success without all sector bytes is not trustworthy
            return ReadResult::DeviceError;
        }
        return ReadResult::Ok;
    }

private:
    SplitQueue<N>* queue_;
    std::optional<std::uint16_t> head_;
    std::uint32_t expected_ = kSectorAndStatus;
    bool poisoned_ = false;
};

}  // namespace aios::kernel::virtio

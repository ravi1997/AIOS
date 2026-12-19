#pragma once

#include <cstdint>
#include <optional>
#include <span>

#include "aios/kernel/virtio/split_queue.hpp"

namespace aios::kernel::virtio {

enum class ReadResult : std::uint8_t { Pending, Ok, DeviceError };

/// One outstanding sector read using shared DMA request, data and status buffers. When the
/// device completion is untrustworthy or a request is abandoned, do not allow another submit
/// until a future device reset/drain implementation can recover the queue.
template <std::uint16_t N>
class SingleSectorRead {
public:
    explicit SingleSectorRead(SplitQueue<N>& queue) noexcept : queue_(&queue) {}

    [[nodiscard]] bool ready() const noexcept { return !poisoned_ && !head_.has_value(); }

    bool submit(std::span<const Buffer> buffers) noexcept {
        if (!ready()) {
            return false;
        }
        const auto submitted = queue_->submit(buffers);
        if (!submitted) {
            abandon();
            return false;
        }
        head_ = *submitted;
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
        constexpr std::uint32_t kFullRead = 512 + 1;  // data and status
        if (completion->len == 0 || completion->len > kFullRead) {
            abandon();
            return ReadResult::DeviceError;
        }
        if (status() != 0) {
            return ReadResult::DeviceError;  // completed error: no data published, may retry
        }
        if (completion->len != kFullRead) {
            abandon();  // success without all sector bytes is not trustworthy
            return ReadResult::DeviceError;
        }
        return ReadResult::Ok;
    }

private:
    SplitQueue<N>* queue_;
    std::optional<std::uint16_t> head_;
    bool poisoned_ = false;
};

}  // namespace aios::kernel::virtio

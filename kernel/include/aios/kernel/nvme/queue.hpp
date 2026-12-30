#pragma once

// NVMe (base specification 1.4) controller registers, commands and queue rings. Hardware-free:
// the driver domain owns the memory the rings live in and rings the doorbells.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace aios::kernel::nvme {

// Controller register offsets in BAR0.
inline constexpr std::size_t kRegCapabilities = 0x00;     ///< CAP, 64-bit
inline constexpr std::size_t kRegVersion = 0x08;          ///< VS
inline constexpr std::size_t kRegConfiguration = 0x14;    ///< CC
inline constexpr std::size_t kRegStatus = 0x1C;           ///< CSTS (bit 0 RDY, bit 1 CFS)
inline constexpr std::size_t kRegAdminQueueAttrs = 0x24;  ///< AQA
inline constexpr std::size_t kRegAdminSubmission = 0x28;  ///< ASQ, 64-bit
inline constexpr std::size_t kRegAdminCompletion = 0x30;  ///< ACQ, 64-bit
inline constexpr std::size_t kDoorbellBase = 0x1000;

struct Capabilities {
    std::uint32_t max_queue_entries = 0;  ///< MQES + 1
    bool contiguous_queues = false;       ///< CQR: queues must be physically contiguous
    std::uint32_t ready_timeout_ms = 0;   ///< TO, in 500 ms units
    std::uint32_t doorbell_stride = 0;    ///< bytes, 4 << DSTRD
    bool nvm_command_set = false;         ///< CSS bit 0
    std::uint64_t min_page_size = 0;      ///< 4 KiB << MPSMIN
    std::uint64_t max_page_size = 0;      ///< 4 KiB << MPSMAX
};

constexpr Capabilities decode_capabilities(std::uint64_t cap) noexcept {
    return {.max_queue_entries = static_cast<std::uint32_t>(cap & 0xFFFFU) + 1U,
            .contiguous_queues = ((cap >> 16) & 1U) != 0,
            .ready_timeout_ms = static_cast<std::uint32_t>((cap >> 24) & 0xFFU) * 500U,
            .doorbell_stride = 4U << ((cap >> 32) & 0xFU),
            .nvm_command_set = ((cap >> 37) & 1U) != 0,
            .min_page_size = 4096ULL << ((cap >> 48) & 0xFU),
            .max_page_size = 4096ULL << ((cap >> 52) & 0xFU)};
}

constexpr std::size_t submission_doorbell(const Capabilities& c, std::uint16_t queue) noexcept {
    return kDoorbellBase + (2U * std::size_t{queue}) * c.doorbell_stride;
}

constexpr std::size_t completion_doorbell(const Capabilities& c, std::uint16_t queue) noexcept {
    return kDoorbellBase + (2U * std::size_t{queue} + 1U) * c.doorbell_stride;
}

/// CC: enabled, NVM command set, 4 KiB pages, round-robin arbitration, 64-byte submission and
/// 16-byte completion entries.
constexpr std::uint32_t controller_configuration() noexcept {
    return 1U | (6U << 16) | (4U << 20);
}

/// AQA: zero-based admin completion (bits 16-27) and submission (bits 0-11) queue sizes.
constexpr std::uint32_t admin_queue_attributes(std::uint32_t submission_entries,
                                               std::uint32_t completion_entries) noexcept {
    return ((completion_entries - 1U) << 16) | (submission_entries - 1U);
}

/// A submission queue entry.
struct Command {
    std::uint32_t cdw0 = 0;  ///< opcode (bits 0-7), command id (bits 16-31)
    std::uint32_t nsid = 0;
    std::uint64_t reserved = 0;
    std::uint64_t metadata = 0;
    std::uint64_t prp1 = 0;
    std::uint64_t prp2 = 0;
    std::uint32_t cdw10 = 0;
    std::uint32_t cdw11 = 0;
    std::uint32_t cdw12 = 0;
    std::uint32_t cdw13 = 0;
    std::uint32_t cdw14 = 0;
    std::uint32_t cdw15 = 0;
};

/// A completion queue entry.
struct Completion {
    std::uint32_t dw0 = 0;
    std::uint32_t dw1 = 0;
    std::uint16_t sq_head = 0;
    std::uint16_t sq_id = 0;
    std::uint16_t cid = 0;
    std::uint16_t status = 0;  ///< phase tag (bit 0), status code (1-8), status code type (9-11)
};

constexpr bool succeeded(const Completion& c) noexcept {
    return (c.status >> 1) == 0;
}
constexpr std::uint8_t status_code(const Completion& c) noexcept {
    return static_cast<std::uint8_t>((c.status >> 1) & 0xFFU);
}

// Admin opcodes.
inline constexpr std::uint8_t kCreateIoSubmissionQueue = 0x01;
inline constexpr std::uint8_t kDeleteIoCompletionQueue = 0x04;
inline constexpr std::uint8_t kCreateIoCompletionQueue = 0x05;
inline constexpr std::uint8_t kIdentify = 0x06;
// NVM opcodes.
inline constexpr std::uint8_t kRead = 0x02;

// Identify CNS values.
inline constexpr std::uint32_t kIdentifyNamespace = 0;
inline constexpr std::uint32_t kIdentifyController = 1;

constexpr std::uint32_t command_dword0(std::uint8_t opcode, std::uint16_t cid) noexcept {
    return std::uint32_t{opcode} | (std::uint32_t{cid} << 16);
}

/// Identify into one 4 KiB page at `page`.
constexpr Command identify(std::uint16_t cid, std::uint32_t cns, std::uint32_t nsid, std::uint64_t page) noexcept {
    return {.cdw0 = command_dword0(kIdentify, cid), .nsid = nsid, .prp1 = page, .cdw10 = cns};
}

/// A physically contiguous I/O completion queue with interrupts off (polled).
constexpr Command create_io_completion_queue(std::uint16_t cid, std::uint16_t queue, std::uint16_t entries,
                                             std::uint64_t base) noexcept {
    return {.cdw0 = command_dword0(kCreateIoCompletionQueue, cid),
            .prp1 = base,
            .cdw10 = (std::uint32_t{static_cast<std::uint16_t>(entries - 1U)} << 16) | queue,
            .cdw11 = 1U};
}

/// Which MSI-X table entry (or MSI vector) a completion queue signals.
struct InterruptVector {
    std::uint16_t value = 0;
};

/// A physically contiguous I/O completion queue whose completions raise interrupt `vector`.
constexpr Command create_io_completion_queue(std::uint16_t cid, std::uint16_t queue, std::uint16_t entries,
                                             std::uint64_t base, InterruptVector vector) noexcept {
    Command c = create_io_completion_queue(cid, queue, entries, base);
    c.cdw11 = (std::uint32_t{vector.value} << 16) | 2U | 1U;  // IV, IEN, PC
    return c;
}

/// A physically contiguous I/O submission queue feeding completion queue `completion`.
constexpr Command create_io_submission_queue(std::uint16_t cid, std::uint16_t queue, std::uint16_t entries,
                                             std::uint64_t base, std::uint16_t completion) noexcept {
    return {.cdw0 = command_dword0(kCreateIoSubmissionQueue, cid),
            .prp1 = base,
            .cdw10 = (std::uint32_t{static_cast<std::uint16_t>(entries - 1U)} << 16) | queue,
            .cdw11 = (std::uint32_t{completion} << 16) | 1U};
}

/// Deletes I/O completion queue `queue` (its submission queues must be gone already).
constexpr Command delete_io_completion_queue(std::uint16_t cid, std::uint16_t queue) noexcept {
    return {.cdw0 = command_dword0(kDeleteIoCompletionQueue, cid), .cdw10 = queue};
}

/// Read `blocks` (1..65536) logical blocks from `lba` into one page at `page`. The caller keeps the
/// transfer within that page.
constexpr Command read(std::uint16_t cid, std::uint32_t nsid, std::uint64_t lba, std::uint32_t blocks,
                       std::uint64_t page) noexcept {
    return {.cdw0 = command_dword0(kRead, cid),
            .nsid = nsid,
            .prp1 = page,
            .cdw10 = static_cast<std::uint32_t>(lba),
            .cdw11 = static_cast<std::uint32_t>(lba >> 32),
            .cdw12 = (blocks - 1U) & 0xFFFFU};
}

// A queue holds 2..65536 entries (a zero-based 16-bit size, at least one slot left empty), so
// 16-bit indices reach every slot.
inline constexpr std::size_t kMinQueueEntries = 2;
inline constexpr std::size_t kMaxQueueEntries = 65536;

constexpr bool valid_queue_size(std::size_t entries) noexcept {
    return entries >= kMinQueueEntries && entries <= kMaxQueueEntries;
}

/// The driver's side of a submission queue: commands go in at the tail; the controller reports how
/// far it has read (the head) in each completion. One slot always stays empty.
class SubmissionRing {
public:
    /// A ring over `slots`, which must hold kMinQueueEntries..kMaxQueueEntries entries.
    static std::optional<SubmissionRing> over(std::span<Command> slots) noexcept {
        if (!valid_queue_size(slots.size())) {
            return std::nullopt;
        }
        return SubmissionRing(slots);
    }

    /// Copies `command` in and returns the new tail to write to the doorbell, or nothing if full.
    std::optional<std::uint16_t> push(const Command& command) noexcept {
        const std::uint16_t next = advance(tail_);
        if (next == head_) {
            return std::nullopt;
        }
        slots_[tail_] = command;
        tail_ = next;
        return tail_;
    }

    /// Records the head a completion reported. A head outside the slots between the current head
    /// and the tail cannot come from a working controller and is refused.
    bool consumed(std::uint16_t head) noexcept {
        if (head >= slots_.size() || distance(head_, head) > distance(head_, tail_)) {
            return false;
        }
        head_ = head;
        return true;
    }

    [[nodiscard]] std::uint16_t tail() const noexcept { return tail_; }

private:
    [[nodiscard]] std::uint16_t advance(std::uint16_t i) const noexcept {
        return static_cast<std::uint16_t>((std::size_t{i} + 1U) % slots_.size());
    }
    [[nodiscard]] std::size_t distance(std::uint16_t from, std::uint16_t to) const noexcept {
        return (std::size_t{to} + slots_.size() - from) % slots_.size();
    }

    explicit SubmissionRing(std::span<Command> slots) noexcept : slots_(slots) {}

    std::span<Command> slots_;
    std::uint16_t head_ = 0;
    std::uint16_t tail_ = 0;
};

/// The driver's side of a completion queue in zeroed memory: an entry is new while its phase tag
/// matches the expected phase, which starts at 1 and flips each time the head wraps.
class CompletionRing {
public:
    /// A ring over `slots`, which must hold kMinQueueEntries..kMaxQueueEntries entries.
    static std::optional<CompletionRing> over(std::span<const Completion> slots) noexcept {
        if (!valid_queue_size(slots.size())) {
            return std::nullopt;
        }
        return CompletionRing(slots);
    }

    /// The next posted completion, or nothing. Advances the head (write it to the doorbell).
    std::optional<Completion> next() noexcept {
        // Device-written memory: read the phase tag first, and the rest only once it shows the entry
        // is new (x86 does not reorder loads with older loads).
        const volatile Completion* slot = &slots_[head_];
        const std::uint16_t status = slot->status;
        if ((status & 1U) != phase_) {
            return std::nullopt;
        }
        const Completion entry{.dw0 = slot->dw0,
                               .dw1 = slot->dw1,
                               .sq_head = slot->sq_head,
                               .sq_id = slot->sq_id,
                               .cid = slot->cid,
                               .status = status};
        head_ = static_cast<std::uint16_t>((std::size_t{head_} + 1U) % slots_.size());
        if (head_ == 0) {
            phase_ ^= 1U;
        }
        return entry;
    }

    [[nodiscard]] std::uint16_t head() const noexcept { return head_; }

private:
    explicit CompletionRing(std::span<const Completion> slots) noexcept : slots_(slots) {}

    std::span<const Completion> slots_;
    std::uint16_t head_ = 0;
    std::uint32_t phase_ = 1;
};

}  // namespace aios::kernel::nvme

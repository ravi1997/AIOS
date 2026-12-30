#pragma once

// NVMe controller bring-up (roadmap M14.4b): reset, admin queue, enable, and admin commands run
// one at a time. I/O queue pairs, polled, and Identify Namespace (roadmap M14.4c1). Hardware-free: `Regs` reaches BAR0
// and waits, so a fake controller tests it.
//
//   Regs::read32(offset) / write32(offset, value)   32-bit registers and doorbells
//   Regs::read64(offset) / write64(offset, value)   CAP, ASQ, ACQ
//   Regs::wait_ms()                                 waits about one millisecond

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <utility>

#include "aios/kernel/nvme/queue.hpp"

namespace aios::kernel::nvme {

enum class BringUpError : std::uint8_t {
    NoNvmCommandSet,      ///< CAP.CSS lacks the NVM command set
    PageSizeUnsupported,  ///< 4 KiB is outside CAP.MPSMIN..MPSMAX
    QueueTooLarge,        ///< rings differ in size or exceed CAP.MQES (admin: 4096), or a bad queue id
    DisableTimeout,       ///< CSTS.RDY stayed set after CC.EN was cleared
    EnableTimeout,        ///< CSTS.RDY never came up within CAP.TO
    ControllerFatal,      ///< CSTS.CFS, or the queue is out of step after an earlier failure
    CommandTimeout,       ///< no completion within kAdminCommandTimeoutMs
    BadCompletion,        ///< a completion for another queue or command, or an impossible head
    CommandFailed,        ///< the command completed with an error status
    /// Creating an I/O submission queue failed and its completion queue could not be deleted: the
    /// controller may still use that queue's memory, so disable it before reusing the memory.
    QueueCleanupFailed,
};

/// How long one command may take.
inline constexpr std::uint32_t kAdminCommandTimeoutMs = 1000;
/// The admin queue holds at most 4096 entries (AQA fields are 12 bits).
inline constexpr std::size_t kMaxAdminEntries = 4096;

/// A queue pair's rings and their physical addresses: page-aligned, zeroed, the same number of
/// slots, each ring within one page or physically contiguous (CAP.CQR).
struct QueueMemory {
    std::span<Command> submission;
    std::span<Completion> completion;
    std::uint64_t submission_phys = 0;
    std::uint64_t completion_phys = 0;
};

namespace detail {

inline constexpr std::uint32_t kReady = 1U;
inline constexpr std::uint32_t kFatal = 2U;

/// Waits until CSTS.RDY equals `ready`, for at most `timeout_ms` ticks. A fatal status ends the
/// wait at once while enabling.
template <class Regs>
std::expected<void, BringUpError> wait_ready(Regs& regs, bool ready, std::uint32_t timeout_ms,
                                             BringUpError timeout) noexcept {
    for (std::uint32_t waited = 0;; ++waited) {
        const std::uint32_t status = regs.read32(kRegStatus);
        if (ready && (status & kFatal) != 0) {
            return std::unexpected(BringUpError::ControllerFatal);
        }
        if (((status & kReady) != 0) == ready) {
            return {};
        }
        if (waited == timeout_ms) {
            return std::unexpected(timeout);
        }
        regs.wait_ms();
    }
}

}  // namespace detail

using AdminMemory = QueueMemory;

template <class Regs>
class AdminQueue;

/// One submission queue and its completion queue. Runs one command at a time and polls for it.
template <class Regs>
class QueuePair {
public:
    /// Submits `command` under the next command id and waits for its completion, polling once a
    /// millisecond.
    std::expected<Completion, BringUpError> run(Command command) noexcept {
        return run(command, [this] {
            regs_->wait_ms();
            return true;
        });
    }

    /// Like run(command), but between looks at the completion queue calls `wait()`, which blocks
    /// until the queue's interrupt may have fired. It returns false to give up. A completion is
    /// still recognised only by its phase tag, so a spurious wake-up costs one more wait. After
    /// kAdminCommandTimeoutMs waits without the completion the command has timed out.
    template <class Wait>
    std::expected<Completion, BringUpError> run(Command command, Wait wait) noexcept {
        if (broken_) {
            return std::unexpected(BringUpError::ControllerFatal);
        }
        const std::uint16_t cid = next_cid_++;
        command.cdw0 = (command.cdw0 & 0xFFFFU) | (std::uint32_t{cid} << 16);
        auto tail = submission_.push(command);
        if (!tail) {
            broken_ = true;  // one command at a time never fills the ring
            return std::unexpected(BringUpError::ControllerFatal);
        }
        regs_->write32(submission_doorbell(caps_, id_), *tail);
        for (std::uint32_t waited = 0;; ++waited) {
            if (auto done = completion_.next(); done) {
                regs_->write32(completion_doorbell(caps_, id_), completion_.head());
                if (done->sq_id != id_ || done->cid != cid || !submission_.consumed(done->sq_head)) {
                    broken_ = true;
                    return std::unexpected(BringUpError::BadCompletion);
                }
                if (!succeeded(*done)) {
                    return std::unexpected(BringUpError::CommandFailed);
                }
                return *done;
            }
            if (waited == kAdminCommandTimeoutMs || !wait()) {
                broken_ = true;  // a late completion would be taken for the next command's
                return std::unexpected(BringUpError::CommandTimeout);
            }
        }
    }

    [[nodiscard]] const Capabilities& capabilities() const noexcept { return caps_; }
    [[nodiscard]] std::uint16_t id() const noexcept { return id_; }

    // One handle per queue: a copy would share the rings with stale cursors and command ids, so a
    // later command could take an earlier one's completion. A moved-from handle runs nothing.
    QueuePair(const QueuePair&) = delete;
    QueuePair& operator=(const QueuePair&) = delete;
    QueuePair(QueuePair&& other) noexcept
        : regs_(other.regs_),
          caps_(other.caps_),
          submission_(other.submission_),
          completion_(other.completion_),
          id_(other.id_),
          next_cid_(other.next_cid_),
          broken_(other.broken_) {
        other.broken_ = true;
    }
    QueuePair& operator=(QueuePair&& other) noexcept {
        if (this != &other) {
            regs_ = other.regs_;
            caps_ = other.caps_;
            submission_ = other.submission_;
            completion_ = other.completion_;
            id_ = other.id_;
            next_cid_ = other.next_cid_;
            broken_ = other.broken_;
            other.broken_ = true;
        }
        return *this;
    }
    ~QueuePair() = default;

private:
    friend class AdminQueue<Regs>;

    QueuePair(Regs& regs, const Capabilities& caps, std::uint16_t id, SubmissionRing submission,
              CompletionRing completion) noexcept
        : regs_(&regs), caps_(caps), submission_(submission), completion_(completion), id_(id) {}

    /// The rings over `memory`, if both have the same valid size of at most `limit` slots.
    static std::optional<std::pair<SubmissionRing, CompletionRing>> rings(const QueueMemory& memory,
                                                                          std::size_t limit) noexcept {
        auto submission = SubmissionRing::over(memory.submission);
        auto completion = CompletionRing::over(memory.completion);
        if (!submission || !completion || memory.completion.size() != memory.submission.size() ||
            memory.submission.size() > limit) {
            return std::nullopt;
        }
        return std::pair{*submission, *completion};
    }

    Regs* regs_;
    Capabilities caps_;
    SubmissionRing submission_;
    CompletionRing completion_;
    std::uint16_t id_;
    std::uint16_t next_cid_ = 0;
    bool broken_ = false;
};

/// Clears CC.EN and waits until the controller has stopped (CSTS.RDY clear). Afterwards it no
/// longer reads or writes the queues, so their memory may be reused.
template <class Regs>
std::expected<void, BringUpError> disable(Regs& regs, const Capabilities& caps) noexcept {
    const std::uint32_t cc = regs.read32(kRegConfiguration);
    if ((cc & 1U) != 0) {
        regs.write32(kRegConfiguration, cc & ~1U);
    }
    return detail::wait_ready(regs, false, caps.ready_timeout_ms, BringUpError::DisableTimeout);
}

/// The admin queue of an enabled controller.
template <class Regs>
class AdminQueue {
public:
    /// Resets the controller, points it at `memory`'s rings, and enables it. Refuses a controller
    /// this driver cannot drive before writing any register.
    static std::expected<AdminQueue, BringUpError> enable(Regs& regs, AdminMemory memory) noexcept {
        const Capabilities caps = decode_capabilities(regs.read64(kRegCapabilities));
        if (!caps.nvm_command_set) {
            return std::unexpected(BringUpError::NoNvmCommandSet);
        }
        if (caps.min_page_size > 4096 || caps.max_page_size < 4096) {
            return std::unexpected(BringUpError::PageSizeUnsupported);
        }
        const auto rings =
            QueuePair<Regs>::rings(memory, std::min<std::size_t>(kMaxAdminEntries, caps.max_queue_entries));
        if (!rings) {
            return std::unexpected(BringUpError::QueueTooLarge);
        }
        if (auto stopped = disable(regs, caps); !stopped) {
            return std::unexpected(stopped.error());
        }
        const auto n = static_cast<std::uint32_t>(memory.submission.size());
        regs.write32(kRegAdminQueueAttrs, admin_queue_attributes(n, n));
        regs.write64(kRegAdminSubmission, memory.submission_phys);
        regs.write64(kRegAdminCompletion, memory.completion_phys);
        regs.write32(kRegConfiguration, controller_configuration());
        if (auto up = detail::wait_ready(regs, true, caps.ready_timeout_ms, BringUpError::EnableTimeout); !up) {
            return std::unexpected(up.error());
        }
        return AdminQueue(QueuePair<Regs>(regs, caps, 0, rings->first, rings->second));
    }

    /// Runs one admin command and waits for it.
    std::expected<Completion, BringUpError> run(const Command& command) noexcept { return admin_.run(command); }

    /// Creates I/O completion queue `id`, then I/O submission queue `id` feeding it, with interrupts
    /// off. If the submission queue is refused, the completion queue is deleted again.
    /// With `interrupt`, the completion queue raises that interrupt vector; run it with a waiter.
    std::expected<QueuePair<Regs>, BringUpError> create_io_queue(
        std::uint16_t id, QueueMemory memory, std::optional<InterruptVector> interrupt = std::nullopt) noexcept {
        const auto rings = QueuePair<Regs>::rings(memory, admin_.caps_.max_queue_entries);
        if (id == 0 || !rings) {
            return std::unexpected(BringUpError::QueueTooLarge);
        }
        // 65536 slots wrap to 0 here; the builders send the zero-based size, 0xFFFF.
        const auto n = static_cast<std::uint16_t>(memory.submission.size());
        const Command make_cq = interrupt ? create_io_completion_queue(0, id, n, memory.completion_phys, *interrupt)
                                          : create_io_completion_queue(0, id, n, memory.completion_phys);
        if (auto cq = admin_.run(make_cq); !cq) {
            return std::unexpected(cq.error());
        }
        if (auto sq = admin_.run(create_io_submission_queue(0, id, n, memory.submission_phys, id)); !sq) {
            if (!admin_.run(delete_io_completion_queue(0, id))) {
                return std::unexpected(BringUpError::QueueCleanupFailed);
            }
            return std::unexpected(sq.error());
        }
        return QueuePair<Regs>(*admin_.regs_, admin_.caps_, id, rings->first, rings->second);
    }

    [[nodiscard]] const Capabilities& capabilities() const noexcept { return admin_.capabilities(); }

private:
    explicit AdminQueue(QueuePair<Regs> admin) noexcept : admin_(std::move(admin)) {}

    QueuePair<Regs> admin_;
};

/// The model number (Identify Controller bytes 24-63), without its space padding.
struct ModelNumber {
    std::array<char, 41> text{};
};

inline ModelNumber model_number(std::span<const std::byte, 4096> identify) noexcept {
    ModelNumber m;
    std::size_t length = 40;
    while (length > 0 && static_cast<char>(identify[24 + length - 1]) == ' ') {
        --length;
    }
    for (std::size_t i = 0; i < length; ++i) {
        const auto c = static_cast<char>(identify[24 + i]);
        m.text[i] = (c >= 0x20 && c < 0x7F) ? c : '?';
    }
    return m;
}

/// What Identify Namespace says about one namespace.
struct NamespaceInfo {
    std::uint64_t blocks = 0;      ///< NSZE
    std::uint32_t block_size = 0;  ///< bytes, from the LBA format in use
};

/// The namespace's size and block size, or nothing for an inactive namespace (NSZE 0), a format
/// index past NLBAF, a format with metadata, or blocks outside 512 bytes..4 KiB.
inline std::optional<NamespaceInfo> namespace_info(std::span<const std::byte, 4096> identify) noexcept {
    std::uint64_t blocks = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        blocks |= static_cast<std::uint64_t>(identify[i]) << (8 * i);
    }
    const auto formats = static_cast<std::uint32_t>(identify[25]);        // NLBAF, zero-based
    const auto in_use = static_cast<std::uint32_t>(identify[26]) & 0xFU;  // FLBAS
    if (blocks == 0 || in_use > formats) {
        return std::nullopt;
    }
    const std::size_t format = 128 + 4 * std::size_t{in_use};
    const auto metadata = static_cast<std::uint32_t>(identify[format]) |
                          (static_cast<std::uint32_t>(identify[format + 1]) << 8);  // LBAF.MS
    const auto lbads = static_cast<std::uint32_t>(identify[format + 2]);
    // Data-only formats: reads carry one data page and no metadata buffer, so a format with
    // metadata (extended or separate, FLBAS bit 4) is refused until metadata is supported.
    if (metadata != 0 || lbads < 9 || lbads > 12) {
        return std::nullopt;
    }
    return NamespaceInfo{.blocks = blocks, .block_size = 1U << lbads};
}

}  // namespace aios::kernel::nvme

#pragma once

// NVMe controller bring-up (roadmap M14.4b): reset, admin queue, enable, and admin commands run
// one at a time. Hardware-free: `Regs` reaches BAR0 and waits, so a fake controller tests it.
//
//   Regs::read32(offset) / write32(offset, value)   32-bit registers and doorbells
//   Regs::read64(offset) / write64(offset, value)   CAP, ASQ, ACQ
//   Regs::wait_ms()                                 waits about one millisecond

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

#include "aios/kernel/nvme/queue.hpp"

namespace aios::kernel::nvme {

enum class BringUpError : std::uint8_t {
    NoNvmCommandSet,      ///< CAP.CSS lacks the NVM command set
    PageSizeUnsupported,  ///< 4 KiB is outside CAP.MPSMIN..MPSMAX
    QueueTooLarge,        ///< the admin rings differ in size or exceed CAP.MQES / 4096
    DisableTimeout,       ///< CSTS.RDY stayed set after CC.EN was cleared
    EnableTimeout,        ///< CSTS.RDY never came up within CAP.TO
    ControllerFatal,      ///< CSTS.CFS, or the queue is out of step after an earlier failure
    CommandTimeout,       ///< no completion within kAdminCommandTimeoutMs
    BadCompletion,        ///< a completion for another queue or command, or an impossible head
    CommandFailed,        ///< the command completed with an error status
};

/// How long one admin command may take.
inline constexpr std::uint32_t kAdminCommandTimeoutMs = 1000;
/// The admin queue holds at most 4096 entries (AQA fields are 12 bits).
inline constexpr std::size_t kMaxAdminEntries = 4096;

/// The admin rings and their physical addresses: page-aligned, zeroed, the same number of slots.
struct AdminMemory {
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

/// The admin queue of an enabled controller. Runs one command at a time and waits for it.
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
        const std::size_t entries = memory.submission.size();
        auto submission = SubmissionRing::over(memory.submission);
        auto completion = CompletionRing::over(memory.completion);
        if (!submission || !completion || memory.completion.size() != entries || entries > kMaxAdminEntries ||
            entries > caps.max_queue_entries) {
            return std::unexpected(BringUpError::QueueTooLarge);
        }
        if (auto stopped = disable(regs, caps); !stopped) {
            return std::unexpected(stopped.error());
        }
        const auto n = static_cast<std::uint32_t>(entries);
        regs.write32(kRegAdminQueueAttrs, admin_queue_attributes(n, n));
        regs.write64(kRegAdminSubmission, memory.submission_phys);
        regs.write64(kRegAdminCompletion, memory.completion_phys);
        regs.write32(kRegConfiguration, controller_configuration());
        if (auto up = detail::wait_ready(regs, true, caps.ready_timeout_ms, BringUpError::EnableTimeout); !up) {
            return std::unexpected(up.error());
        }
        return AdminQueue(regs, caps, *submission, *completion);
    }

    /// Submits `command` under the next command id and waits for its completion.
    std::expected<Completion, BringUpError> run(Command command) noexcept {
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
        regs_->write32(submission_doorbell(caps_, 0), *tail);
        for (std::uint32_t waited = 0;; ++waited) {
            if (auto done = completion_.next(); done) {
                regs_->write32(completion_doorbell(caps_, 0), completion_.head());
                if (done->sq_id != 0 || done->cid != cid || !submission_.consumed(done->sq_head)) {
                    broken_ = true;
                    return std::unexpected(BringUpError::BadCompletion);
                }
                if (!succeeded(*done)) {
                    return std::unexpected(BringUpError::CommandFailed);
                }
                return *done;
            }
            if (waited == kAdminCommandTimeoutMs) {
                broken_ = true;  // a late completion would be taken for the next command's
                return std::unexpected(BringUpError::CommandTimeout);
            }
            regs_->wait_ms();
        }
    }

    [[nodiscard]] const Capabilities& capabilities() const noexcept { return caps_; }

private:
    AdminQueue(Regs& regs, const Capabilities& caps, SubmissionRing submission, CompletionRing completion) noexcept
        : regs_(&regs), caps_(caps), submission_(submission), completion_(completion) {}

    Regs* regs_;
    Capabilities caps_;
    SubmissionRing submission_;
    CompletionRing completion_;
    std::uint16_t next_cid_ = 0;
    bool broken_ = false;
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

}  // namespace aios::kernel::nvme

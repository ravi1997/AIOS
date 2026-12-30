// NVMe driver domain (roadmap M14.4c2, M14.4c3a, M14.4c3b). It holds only capabilities, by handle:
//   0 console (Write), 1..5 DMA pages (Read, Write): admin submission ring, admin completion
//   ring, I/O submission ring, I/O completion ring, data page; 6.. the controller's BAR0 pages
//   (Read, Write), `bar_pages` of them, as far as the doorbells of I/O queue 1; then the block
//   service endpoint (Receive), then the interrupt endpoint (Receive).
// The kernel has turned on memory decoding and bus mastering and left the controller disabled.
// The domain enables it with an admin queue, identifies the controller and namespace 1, creates
// I/O queue pair 1, whose completions raise MSI-X entry 0, which the kernel turns into a
// notification on the interrupt endpoint (M14.4c3b): I/O commands wait there instead of polling.
// It reads LBA 0 and prints its first line. Then it serves 512-byte sector reads
// over the block protocol (aios/user/block.hpp) until told to stop; the namespace is read-only to
// it, so stage, write and flush are refused. Last it disables the controller.
// Exits 0, or the step that failed.
// TODO(roadmap M14.8): nothing confines the controller's DMA to the five DMA pages yet: the domain
// programs queue and buffer addresses itself, so it is trusted for DMA until the IOMMU does that.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "aios/kernel/nvme/controller.hpp"
#include "aios/user/block.hpp"
#include "aios/user/sys.hpp"

namespace {

namespace user = aios::user;
namespace nvme = aios::kernel::nvme;

constexpr std::uint64_t kConsole = 0;
constexpr std::uint64_t kFirstDmaCap = 1;
constexpr std::uint64_t kDmaPages = 5;
constexpr std::uint64_t kFirstBarCap = kFirstDmaCap + kDmaPages;

constexpr std::uint64_t kDma = 0x10000000;
constexpr std::uint64_t kBar = 0x20000000;
constexpr std::uint64_t kPage = 4096;
constexpr std::size_t kEntries = 8;
constexpr std::uint32_t kNamespace = 1;

enum Dma : std::uint64_t { AdminSq, AdminCq, IoSq, IoCq, Data };

/// BAR0 through the domain's own mapping, bounded by the pages it was given.
struct Regs {
    std::uint64_t limit;
    [[nodiscard]] std::uint32_t read32(std::size_t off) const noexcept {
        return off + 4 <= limit ? *reinterpret_cast<const volatile std::uint32_t*>(kBar + off) : 0xFFFF'FFFFU;
    }
    void write32(std::size_t off, std::uint32_t v) const noexcept {
        if (off + 4 <= limit) {
            *reinterpret_cast<volatile std::uint32_t*>(kBar + off) = v;
        }
    }
    [[nodiscard]] std::uint64_t read64(std::size_t off) const noexcept {
        return off + 8 <= limit ? *reinterpret_cast<const volatile std::uint64_t*>(kBar + off) : 0;
    }
    void write64(std::size_t off, std::uint64_t v) const noexcept {
        if (off + 8 <= limit) {
            *reinterpret_cast<volatile std::uint64_t*>(kBar + off) = v;
        }
    }
    /// About a millisecond by the kernel's clock; without one, a fixed spin.
    static void wait_ms() noexcept {
        aios::kernel::sys::ClockReading start{};
        if (user::clock(start) != user::SysError::Ok) {
            for (int i = 0; i < 100'000; ++i) {
                asm volatile("pause");
            }
            return;
        }
        aios::kernel::sys::ClockReading now = start;
        while (user::clock(now) == user::SysError::Ok && now.monotonic_ns - start.monotonic_ns < 1'000'000) {
            asm volatile("pause");
        }
    }
};

/// The bit the kernel notifies the interrupt endpoint with on MSI-X entry 0 (kmain binds it), and
/// the two bits this driver's own timeouts use on the same endpoint, alternately.
constexpr std::uint64_t kInterruptBit = 1;
constexpr std::uint64_t kTimeoutBits[2] = {2, 4};
/// How long one wait for a completion interrupt may take before the command counts as lost.
constexpr std::uint64_t kInterruptTimeoutMs = 500;

/// What the waits share (user images have no .data/.bss, so it lives in aios_main).
struct WaitState {
    std::uint64_t wakes = 0;  ///< notifications actually woken on
    std::uint64_t arms = 0;   ///< timeouts armed, whose parity picks the timeout bit
};

/// Blocks until the interrupt endpoint is notified, or until a timeout (roadmap M14.9b) says the
/// interrupt is not coming: then false, so QueuePair::run reports CommandTimeout. Successive waits
/// arm their timeouts with alternating bits: the previous wait's timeout may have fired after its
/// interrupt and before it was cancelled, and its bit, pending until this wait takes it, is then
/// told apart from this wait's own and ignored.
struct InterruptWait {
    std::uint64_t endpoint;
    WaitState* state;
    bool operator()() const noexcept {
        const std::uint64_t mine = kTimeoutBits[state->arms++ % 2];
        if (user::timeout(endpoint, mine, kInterruptTimeoutMs) != user::SysError::Ok) {
            return false;  // without a timeout a lost interrupt would block for good
        }
        for (;;) {
            user::Message note;
            const auto bits = user::wait(endpoint, note) == user::SysError::Ok
                                  ? note.as<std::uint64_t>(aios::kernel::ipc::kNotificationTag)
                                  : std::nullopt;
            if (!bits) {
                return false;
            }
            if ((*bits & kInterruptBit) != 0) {
                (void)user::timeout(endpoint, 0, 0);
                ++state->wakes;
                return true;
            }
            if ((*bits & mine) != 0) {
                return false;  // this wait's own timeout: the interrupt is lost
            }
            // Only the previous wait's timeout: keep waiting.
        }
    }
};

std::byte* page(Dma which) noexcept {
    return reinterpret_cast<std::byte*>(kDma + which * kPage);
}

namespace block = aios::user::block;

/// Serves the block protocol on `service` until a stop request. Sectors are 512 bytes, the
/// namespace's block size; anything else was refused before. Returns 0, or why it stopped.
std::uint64_t serve(std::uint64_t service, nvme::QueuePair<Regs>& io, InterruptWait irq, std::uint64_t blocks,
                    std::uint64_t data_phys) noexcept {
    const auto* data = reinterpret_cast<const char*>(page(Data));
    for (;;) {
        user::Message request;
        if (user::recv(service, request) != user::SysError::Ok) {
            return 70;
        }
        user::SysError replied = user::SysError::Ok;
        if (request.tag == block::kStopTag) {
            (void)user::reply(user::Message::of(block::kStopTag, std::uint64_t{0}));
            return 0;
        }
        if (request.tag == block::kStageTag || request.tag == block::kWriteTag || request.tag == block::kFlushTag) {
            replied = user::reply(user::Message::of(request.tag, block::Status{.status = block::kReadOnly}));
        } else {
            block::ReadReply out{};
            if (auto r = request.as<block::ReadRequest>(block::kReadTag); r) {
                if (r->sector >= blocks) {
                    out.status = block::kOutOfRange;
                } else if (!io.run(nvme::read(0, kNamespace, r->sector, 1, data_phys), irq)) {
                    out.status = block::kDeviceError;
                } else {
                    out.status = block::kOk;
                    out.checksum = block::checksum(data, 512);
                    for (std::size_t i = 0; i < sizeof out.head; ++i) {
                        out.head[i] = data[i];
                    }
                }
            }
            replied = user::reply(user::Message::of(block::kReadTag, out));
        }
        // Send and Call use the same right, so a one-way request has no caller; that is no failure.
        if (replied != user::SysError::Ok && replied != user::SysError::NoCaller) {
            return 71;
        }
    }
}

}  // namespace

extern "C" std::uint64_t aios_main(std::uint64_t bar_pages, std::uint64_t /*unused*/) noexcept {
    std::uint64_t phys[kDmaPages] = {};
    for (std::uint64_t i = 0; i < kDmaPages; ++i) {
        if (user::map_frame(kFirstDmaCap + i, kDma + i * kPage) != user::SysError::Ok ||
            user::frame_address(kFirstDmaCap + i, phys[i]) != user::SysError::Ok) {
            return 10;
        }
    }
    for (std::uint64_t i = 0; i < bar_pages; ++i) {
        if (user::map_frame(kFirstBarCap + i, kBar + i * kPage) != user::SysError::Ok) {
            return 11;
        }
    }
    Regs regs{.limit = bar_pages * kPage};
    const std::uint64_t service = kFirstBarCap + bar_pages;
    // A completion already posted when the driver looks needs no wait, so the boot test asks for at
    // least one real wake on a notification, not just a delivered interrupt (below).
    // Its timeouts may not use the bit MSI-X notifies with (roadmap M14.9c): one never passes for it.
    if (user::timeout(service + 1, kInterruptBit, 1) != user::SysError::BitsInUse) {
        return 12;
    }
    WaitState waits{};
    const InterruptWait irq{.endpoint = service + 1, .state = &waits};
    auto ring = [&](Dma sq, Dma cq) {
        return nvme::QueueMemory{.submission = {reinterpret_cast<nvme::Command*>(page(sq)), kEntries},
                                 .completion = {reinterpret_cast<nvme::Completion*>(page(cq)), kEntries},
                                 .submission_phys = phys[sq],
                                 .completion_phys = phys[cq]};
    };
    auto admin = nvme::AdminQueue<Regs>::enable(regs, ring(AdminSq, AdminCq));
    if (!admin) {
        return 20 + static_cast<std::uint64_t>(admin.error());
    }
    const auto data = std::span<const std::byte, 4096>(page(Data), 4096);
    std::uint64_t failed = 0;
    if (!admin->run(nvme::identify(0, nvme::kIdentifyController, 0, phys[Data]))) {
        failed = 30;
    } else {
        (void)user::print(kConsole, "AIOS user: NVMe driver domain enabled \"");
        const nvme::ModelNumber model = nvme::model_number(data);
        std::size_t len = 0;
        while (model.text[len] != '\0') {
            ++len;
        }
        (void)user::debug_write(kConsole, model.text.data(), len);
        (void)user::print(kConsole, "\"\n");
    }
    std::optional<nvme::NamespaceInfo> ns;
    if (failed == 0 && (!admin->run(nvme::identify(0, nvme::kIdentifyNamespace, kNamespace, phys[Data])) ||
                        !(ns = nvme::namespace_info(data)))) {
        failed = 31;
    }
    if (failed == 0) {
        auto io = admin->create_io_queue(1, ring(IoSq, IoCq), nvme::InterruptVector{0});
        if (!io) {
            failed = 40 + static_cast<std::uint64_t>(io.error());
        } else if (!io->run(nvme::read(0, kNamespace, 0, 1, phys[Data]), irq)) {
            failed = 50;
        } else {
            std::size_t len = 0;
            const auto* bytes = reinterpret_cast<const char*>(page(Data));
            while (len < ns->block_size && bytes[len] != '\n' && bytes[len] != '\0') {
                ++len;
            }
            (void)user::print(kConsole, "AIOS user: NVMe LBA 0: ");
            (void)user::debug_write(kConsole, bytes, len);
            (void)user::print(kConsole, "\n");
            failed = ns->block_size == 512 ? serve(service, *io, irq, ns->blocks, phys[Data]) : 72;
            if (failed == 0 && waits.wakes == 0) {
                failed = 73;  // every completion was already there: the interrupt path never ran
            } else if (failed == 0) {
                (void)user::print(kConsole, "AIOS user: NVMe driver woke on an MSI-X notification\n");
            }
        }
    }
    // Stop the controller before the kernel takes the pages back.
    if (!nvme::disable(regs, admin->capabilities())) {
        return 60;
    }
    return failed;
}

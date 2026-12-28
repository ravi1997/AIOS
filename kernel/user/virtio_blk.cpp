// virtio-blk driver domain (roadmap M7.3c). It holds only capabilities, by handle:
//   0 console (Write), 1 the device's PCI configuration page (Read), 2 one DMA page (Read, Write),
//   3.. the pages of the BAR that holds the virtio structures (Read, Write), `bar_pages` of them,
//   then the endpoint the kernel notifies on the device's MSI-X entry 0 (Receive).
// It finds the virtio structures, sets the device up with one 8-entry queue on MSI-X entry 0, reads
// sector 0, waits on the endpoint for the completion interrupt, and prints the sector's first line.
// Then it serves sector reads, staged writes and flushes (aios/user/block.hpp) on the next endpoint
// (Receive) until told to stop. Exits 0, or the step that failed.

#include <cstdint>

#include "aios/kernel/virtio/block_read.hpp"
#include "aios/kernel/virtio/pci_caps.hpp"
#include "aios/kernel/virtio/split_queue.hpp"
#include "aios/user/block.hpp"
#include "aios/user/sys.hpp"

namespace {

namespace user = aios::user;
namespace block = aios::user::block;
namespace virtio = aios::kernel::virtio;

constexpr std::uint64_t kConsole = 0;
constexpr std::uint64_t kConfigCap = 1;
constexpr std::uint64_t kDmaCap = 2;
constexpr std::uint64_t kFirstBarCap = 3;

constexpr std::uint64_t kDma = 0x10000000;
constexpr std::uint64_t kBar = 0x20000000;
constexpr std::uint64_t kConfig = 0x30000000;

// Layout of the DMA page.
constexpr std::uint64_t kDescOff = 0;
constexpr std::uint64_t kAvailOff = 512;
constexpr std::uint64_t kUsedOff = 1024;
constexpr std::uint64_t kHeaderOff = 2048;
constexpr std::uint64_t kStatusOff = 2064;
constexpr std::uint64_t kDataOff = 3072;   // 512 bytes the device reads into
constexpr std::uint64_t kStageOff = 3584;  // 512 bytes staged for the next write
constexpr std::uint16_t kQueueSize = 8;

// Common configuration registers (virtio 1.x, 4.1.4.3).
constexpr std::uint64_t kDeviceFeatureSelect = 0x00;
constexpr std::uint64_t kDeviceFeature = 0x04;
constexpr std::uint64_t kDriverFeatureSelect = 0x08;
constexpr std::uint64_t kDriverFeature = 0x0C;
constexpr std::uint64_t kDeviceStatus = 0x14;
constexpr std::uint64_t kConfigMsixVector = 0x10;
constexpr std::uint64_t kQueueSelect = 0x16;
constexpr std::uint64_t kQueueSizeReg = 0x18;
constexpr std::uint64_t kQueueMsixVector = 0x1A;
constexpr std::uint64_t kQueueEnable = 0x1C;
constexpr std::uint16_t kNoVector = 0xFFFF;
constexpr std::uint64_t kQueueNotifyOff = 0x1E;
constexpr std::uint64_t kQueueDesc = 0x20;
constexpr std::uint64_t kQueueDriver = 0x28;
constexpr std::uint64_t kQueueDevice = 0x30;

constexpr std::uint8_t kAcknowledge = 1;
constexpr std::uint8_t kDriver = 2;
constexpr std::uint8_t kDriverOk = 4;
constexpr std::uint8_t kFeaturesOk = 8;

template <class T>
T mmio_read(std::uint64_t addr) noexcept {
    return *reinterpret_cast<const volatile T*>(addr);
}

template <class T>
void mmio_write(std::uint64_t addr, T value) noexcept {
    *reinterpret_cast<volatile T*>(addr) = value;
}

struct BlkRequest {
    std::uint32_t type = 0;  // virtio::kBlockRead, kBlockWrite or kBlockFlush
    std::uint32_t reserved = 0;
    std::uint64_t sector = 0;
};

}  // namespace

extern "C" std::uint64_t aios_main(std::uint64_t bar_pages, std::uint64_t bar_index) noexcept {
    if (user::map_frame(kConfigCap, kConfig) != user::SysError::Ok ||
        user::map_frame(kDmaCap, kDma) != user::SysError::Ok) {
        return 10;
    }
    for (std::uint64_t i = 0; i < bar_pages; ++i) {
        if (user::map_frame(kFirstBarCap + i, kBar + i * 4096) != user::SysError::Ok) {
            return 11;
        }
    }
    std::uint64_t dma_phys = 0;
    if (user::frame_address(kDmaCap, dma_phys) != user::SysError::Ok) {
        return 12;
    }
    auto caps = virtio::read_caps([](std::size_t at) { return mmio_read<std::uint8_t>(kConfig + at); });
    if (!caps) {
        return 13;
    }
    for (const virtio::Region& r : {caps->common, caps->notify, caps->device}) {
        if (r.bar != bar_index || r.offset + r.length > bar_pages * 4096) {
            return 14;  // the kernel only gave us one BAR
        }
    }
    const std::uint64_t common = kBar + caps->common.offset;

    mmio_write<std::uint8_t>(common + kDeviceStatus, 0);  // reset
    while (mmio_read<std::uint8_t>(common + kDeviceStatus) != 0) {
    }
    mmio_write<std::uint8_t>(common + kDeviceStatus, kAcknowledge | kDriver);
    mmio_write<std::uint32_t>(common + kDeviceFeatureSelect, 1);
    if ((mmio_read<std::uint32_t>(common + kDeviceFeature) & 1U) == 0) {
        return 15;  // not a virtio 1.x device
    }
    mmio_write<std::uint32_t>(common + kDeviceFeatureSelect, 0);
    const virtio::BlockFeatures features =
        virtio::negotiate_block_features(mmio_read<std::uint32_t>(common + kDeviceFeature));
    mmio_write<std::uint32_t>(common + kDriverFeatureSelect, 0);
    mmio_write<std::uint32_t>(common + kDriverFeature, features.driver);
    mmio_write<std::uint32_t>(common + kDriverFeatureSelect, 1);
    mmio_write<std::uint32_t>(common + kDriverFeature, 1);  // VIRTIO_F_VERSION_1 only
    mmio_write<std::uint8_t>(common + kDeviceStatus, kAcknowledge | kDriver | kFeaturesOk);
    if ((mmio_read<std::uint8_t>(common + kDeviceStatus) & kFeaturesOk) == 0) {
        return 16;
    }

    mmio_write<std::uint16_t>(common + kQueueSelect, 0);
    if (mmio_read<std::uint16_t>(common + kQueueSizeReg) < kQueueSize) {
        return 17;
    }
    mmio_write<std::uint16_t>(common + kQueueSizeReg, kQueueSize);
    mmio_write<std::uint16_t>(common + kConfigMsixVector, kNoVector);
    mmio_write<std::uint16_t>(common + kQueueMsixVector, 0);
    if (mmio_read<std::uint16_t>(common + kQueueMsixVector) != 0) {
        return 21;  // the device refused MSI-X entry 0 for the queue
    }
    mmio_write<std::uint64_t>(common + kQueueDesc, dma_phys + kDescOff);
    mmio_write<std::uint64_t>(common + kQueueDriver, dma_phys + kAvailOff);
    mmio_write<std::uint64_t>(common + kQueueDevice, dma_phys + kUsedOff);
    const std::uint16_t notify_off = mmio_read<std::uint16_t>(common + kQueueNotifyOff);
    mmio_write<std::uint16_t>(common + kQueueEnable, 1);
    mmio_write<std::uint8_t>(common + kDeviceStatus, kAcknowledge | kDriver | kFeaturesOk | kDriverOk);

    virtio::SplitQueue<kQueueSize> queue(reinterpret_cast<virtio::Descriptor*>(kDma + kDescOff),
                                         reinterpret_cast<virtio::AvailRing<kQueueSize>*>(kDma + kAvailOff),
                                         reinterpret_cast<virtio::UsedRing<kQueueSize>*>(kDma + kUsedOff));
    virtio::SingleSectorRead<kQueueSize> pending{queue};
    const std::uint64_t notify_addr = kBar + caps->notify.offset + std::uint64_t{notify_off} * caps->notify_multiplier;
    const std::uint64_t irq_endpoint = kFirstBarCap + bar_pages;
    const std::uint64_t service_endpoint = irq_endpoint + 1;
    const auto capacity = mmio_read<std::uint64_t>(kBar + caps->device.offset);  // in 512-byte sectors

    // Runs one request and waits for it. No polling: blocks on the interrupt endpoint until the
    // kernel turns the device's interrupt into a notification. Wait (not Recv) works while a
    // client's call is still owed its reply. A read fills the data area; a write sends the staged
    // sector; a flush carries no data.
    auto run_request = [&](std::uint32_t type, std::uint64_t sector) -> std::uint64_t {
        // A failed/abandoned request may still own the DMA page. Check before writing it.
        if (!pending.ready()) {
            return block::kDeviceError;
        }
        *reinterpret_cast<BlkRequest*>(kDma + kHeaderOff) = BlkRequest{.type = type, .reserved = 0, .sector = sector};
        mmio_write<std::uint8_t>(kDma + kStatusOff, 0xFF);
        const virtio::Buffer header{.addr = dma_phys + kHeaderOff, .len = sizeof(BlkRequest), .device_writes = false};
        const virtio::Buffer status{.addr = dma_phys + kStatusOff, .len = 1, .device_writes = true};
        const virtio::Buffer read_chain[] = {
            header, {.addr = dma_phys + kDataOff, .len = 512, .device_writes = true}, status};
        const virtio::Buffer write_chain[] = {
            header, {.addr = dma_phys + kStageOff, .len = 512, .device_writes = false}, status};
        const virtio::Buffer flush_chain[] = {header, status};
        const bool submitted = type == virtio::kBlockRead    ? pending.submit(read_chain)
                               : type == virtio::kBlockWrite ? pending.submit(write_chain, virtio::kStatusOnly)
                                                             : pending.submit(flush_chain, virtio::kStatusOnly);
        if (!submitted) {
            return block::kDeviceError;
        }
        mmio_write<std::uint16_t>(notify_addr, 0);
        for (int waits = 0;; ++waits) {
            user::Message note;
            if (waits == 8 || user::wait(irq_endpoint, note) != user::SysError::Ok ||
                note.tag != aios::kernel::ipc::kNotificationTag) {
                pending.abandon();
                return block::kDeviceError;
            }
            const auto result = pending.poll([] { return mmio_read<std::uint8_t>(kDma + kStatusOff); });
            if (result != virtio::ReadResult::Pending) {
                return result == virtio::ReadResult::Ok ? block::kOk : block::kDeviceError;
            }
        }
    };
    auto read_sector = [&](std::uint64_t sector) -> std::uint64_t {
        return sector >= capacity ? block::kOutOfRange : run_request(virtio::kBlockRead, sector);
    };
    auto* staged = reinterpret_cast<char*>(kDma + kStageOff);
    auto clear_stage = [&] {
        for (std::size_t i = 0; i < 512; ++i) {
            staged[i] = 0;
        }
    };
    clear_stage();

    if (read_sector(0) != block::kOk) {
        return 19;
    }
    (void)user::print(kConsole, "AIOS user: virtio-blk request completed by its interrupt\n");
    const auto* data = reinterpret_cast<const char*>(kDma + kDataOff);
    std::size_t len = 0;
    while (len < 128 && data[len] != '\n' && data[len] != '\0') {
        ++len;
    }
    constexpr char kPrefix[] = "AIOS user: virtio-blk sector 0: ";
    (void)user::print(kConsole, kPrefix);
    (void)user::debug_write(kConsole, data, len);
    (void)user::print(kConsole, "\n");

    // Serve reads until a client asks us to stop.
    for (;;) {
        user::Message request;
        if (user::recv(service_endpoint, request) != user::SysError::Ok) {
            return 22;
        }
        if (request.tag == block::kStopTag) {
            (void)user::reply(user::Message::of(block::kStopTag, std::uint64_t{0}));
            return 0;
        }
        if (request.tag == block::kStageTag || request.tag == block::kWriteTag || request.tag == block::kFlushTag) {
            block::Status out{};
            if (auto r = request.as<block::StageRequest>(block::kStageTag); r) {
                if (r->length <= sizeof r->bytes && r->offset <= 512 - r->length) {
                    for (std::uint32_t i = 0; i < r->length; ++i) {
                        staged[r->offset + i] = r->bytes[i];
                    }
                    out.status = block::kOk;
                }
            } else if (auto w = request.as<block::WriteRequest>(block::kWriteTag); w) {
                out.status = features.read_only      ? block::kReadOnly
                             : w->sector >= capacity ? block::kOutOfRange
                                                     : run_request(virtio::kBlockWrite, w->sector);
                if (out.status == block::kOk) {
                    clear_stage();
                }
            } else if (request.tag == block::kFlushTag) {
                out.status = features.flush ? run_request(virtio::kBlockFlush, 0) : block::kUnsupported;
            }
            const auto replied = user::reply(user::Message::of(request.tag, out));
            if (replied != user::SysError::Ok && replied != user::SysError::NoCaller) {
                return 23;
            }
            continue;
        }
        block::ReadReply out{};
        if (auto r = request.as<block::ReadRequest>(block::kReadTag); r) {
            out.status = read_sector(r->sector);
            if (out.status == block::kOk) {
                out.checksum = block::checksum(data, 512);
                for (std::size_t i = 0; i < sizeof out.head; ++i) {
                    out.head[i] = data[i];
                }
            }
        }
        const auto replied = user::reply(user::Message::of(block::kReadTag, out));
        // Send and Call use the same endpoint right, so a one-way request may have no caller.
        // It must not kill the service.
        if (replied != user::SysError::Ok && replied != user::SysError::NoCaller) {
            return 23;
        }
    }
}

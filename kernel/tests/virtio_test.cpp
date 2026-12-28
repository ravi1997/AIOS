#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include <doctest/doctest.h>

#include "../user/include/aios/user/block.hpp"
#include "aios/kernel/virtio/block_read.hpp"
#include "aios/kernel/virtio/pci_caps.hpp"
#include "aios/kernel/virtio/split_queue.hpp"

using namespace aios::kernel::virtio;

namespace {

constexpr std::uint16_t kSize = 4;

struct Ring {
    alignas(16) std::array<Descriptor, kSize> desc{};
    alignas(2) AvailRing<kSize> avail{};
    alignas(4) UsedRing<kSize> used{};
    SplitQueue<kSize> q{desc.data(), &avail, &used};

    /// What the device does: take the next available head and report it used with `len` bytes.
    void device_completes(std::uint32_t len) {
        const std::uint16_t head = avail.ring[device_seen % kSize];
        ++device_seen;
        used.ring[used.idx % kSize] = UsedElem{.id = head, .len = len};
        used.idx = static_cast<std::uint16_t>(used.idx + 1);
    }
    std::uint16_t device_seen = 0;
};

}  // namespace

TEST_CASE("a request chain links its descriptors and publishes the head") {
    Ring r;
    const std::array<Buffer, 3> chain{Buffer{.addr = 0x1000, .len = 16, .device_writes = false},
                                      Buffer{.addr = 0x2000, .len = 512, .device_writes = true},
                                      Buffer{.addr = 0x3000, .len = 1, .device_writes = true}};
    const std::uint16_t head = r.q.submit(chain).value();
    CHECK(r.avail.idx == 1);
    CHECK(r.avail.ring[0] == head);
    const Descriptor& d0 = r.desc[head];
    CHECK(d0.addr == 0x1000);
    CHECK(d0.flags == kDescNext);
    const Descriptor& d1 = r.desc[d0.next];
    CHECK(d1.flags == (kDescNext | kDescWrite));
    const Descriptor& d2 = r.desc[d1.next];
    CHECK(d2.flags == kDescWrite);
    CHECK(d2.len == 1);
    CHECK(r.q.free_descriptors() == 1);
}

TEST_CASE("completions come back in order and free their descriptors") {
    Ring r;
    const std::array<Buffer, 2> two{Buffer{.addr = 1, .len = 1}, Buffer{.addr = 2, .len = 2}};
    const std::uint16_t a = r.q.submit(two).value();
    const std::uint16_t b = r.q.submit(two).value();
    CHECK_FALSE(r.q.poll().has_value());
    r.device_completes(7);
    r.device_completes(9);
    const Completion first = r.q.poll().value();
    CHECK(first.head == a);
    CHECK(first.len == 7);
    CHECK(r.q.poll().value().head == b);
    CHECK_FALSE(r.q.poll().has_value());
    CHECK(r.q.free_descriptors() == kSize);
}

TEST_CASE("a chain longer than the free descriptors is refused without side effects") {
    Ring r;
    const std::array<Buffer, 3> three{};
    REQUIRE(r.q.submit(three).has_value());
    CHECK(r.q.submit(three).error() == QueueError::Full);
    CHECK(r.q.submit(std::span<const Buffer>{}).error() == QueueError::Empty);
    CHECK(r.avail.idx == 1);
    CHECK(r.q.free_descriptors() == 1);
}

TEST_CASE("a used entry naming a descriptor that is not in flight is reported, not trusted") {
    Ring r;
    const std::array<Buffer, 1> one{};
    REQUIRE(r.q.submit(one).has_value());
    r.used.ring[0] = UsedElem{.id = 3, .len = 0};  // never submitted
    r.used.idx = 1;
    CHECK(r.q.poll().error() == QueueError::BadCompletion);
    r.used.ring[1] = UsedElem{.id = 99, .len = 0};  // out of range
    r.used.idx = 2;
    CHECK(r.q.poll().error() == QueueError::BadCompletion);
}

TEST_CASE("descriptors are reused across many rounds (index wrap-around)") {
    Ring r;
    const std::array<Buffer, 2> two{};
    bool all_ok = true;
    for (int round = 0; round < 70000 && all_ok; ++round) {
        all_ok = r.q.submit(two).has_value();
        r.device_completes(0);
        all_ok = all_ok && r.q.poll().has_value();
    }
    CHECK(all_ok);
    CHECK(r.q.free_descriptors() == kSize);
}

namespace {

// A function's configuration space with a capability list.
struct Config {
    std::array<std::uint32_t, 64> words{};
    std::uint8_t byte(std::size_t at) const { return static_cast<std::uint8_t>(words[at / 4] >> (8 * (at % 4))); }
    void set(std::size_t at, std::uint8_t v) {
        auto& w = words[at / 4];
        w = (w & ~(0xFFU << (8 * (at % 4)))) | (std::uint32_t{v} << (8 * (at % 4)));
    }
    void set32(std::size_t at, std::uint32_t v) { words[at / 4] = v; }
    void cap(std::size_t at, std::uint8_t next, std::uint8_t type, std::uint8_t bar, std::uint32_t offset,
             std::uint32_t length) {
        set(at, 0x09);
        set(at + 1, next);
        set(at + 2, type == 2 ? 20 : 16);
        set(at + 3, type);
        set(at + 4, bar);
        set32(at + 8, offset);
        set32(at + 12, length);
    }
};

}  // namespace

TEST_CASE("virtio PCI capabilities give each structure's BAR, offset and length") {
    Config c;
    c.set32(0x04, 0x00100000);  // status: capability list present
    c.set(0x34, 0x40);
    c.cap(0x40, 0x54, 1, 4, 0x0000, 0x38);  // common
    c.set(0x54, 0x05);                      // an MSI capability in between
    c.set(0x55, 0x60);
    c.cap(0x60, 0x74, 2, 4, 0x3000, 0x1000);  // notify
    c.set32(0x70, 4);                         // notify_off_multiplier
    c.cap(0x74, 0x84, 3, 4, 0x1000, 0x1000);  // ISR
    c.cap(0x84, 0x00, 4, 4, 0x2000, 0x1000);  // device-specific
    const PciCaps caps = read_caps([&](std::size_t at) { return c.byte(at); }).value();
    CHECK(caps.common.bar == 4);
    CHECK(caps.common.length == 0x38);
    CHECK(caps.notify.offset == 0x3000);
    CHECK(caps.notify_multiplier == 4);
    CHECK(caps.isr.offset == 0x1000);
    CHECK(caps.device.offset == 0x2000);
}

TEST_CASE("a capability list that loops or lacks a structure is refused") {
    Config c;
    c.set32(0x04, 0x00100000);
    c.set(0x34, 0x40);
    c.cap(0x40, 0x40, 1, 0, 0, 0x38);  // points at itself
    CHECK(read_caps([&](std::size_t at) { return c.byte(at); }).error() == CapsError::Malformed);
    c.cap(0x40, 0x00, 1, 0, 0, 0x38);  // common only
    CHECK(read_caps([&](std::size_t at) { return c.byte(at); }).error() == CapsError::Missing);
    Config none;
    CHECK(read_caps([&](std::size_t at) { return none.byte(at); }).error() == CapsError::Missing);
}

TEST_CASE("a malformed completion poisons the single-sector DMA queue before it can be reused") {
    Ring r;
    SingleSectorRead<kSize> read{r.q};
    const std::array<Buffer, 1> buffer{};
    REQUIRE(read.ready());
    REQUIRE(read.submit(buffer));
    CHECK_FALSE(read.ready());
    r.used.ring[0] = UsedElem{.id = 99, .len = 0};
    r.used.idx = 1;
    CHECK(read.poll([] { return std::uint8_t{0}; }) == ReadResult::DeviceError);
    CHECK_FALSE(read.ready());
    CHECK_FALSE(read.submit(buffer));
    CHECK(r.avail.idx == 1);
}

TEST_CASE("a valid but unexpected completion head cannot complete a different sector") {
    Ring r;
    const std::array<Buffer, 1> buffer{};
    REQUIRE(r.q.submit(buffer).has_value());
    SingleSectorRead<kSize> read{r.q};
    REQUIRE(read.submit(buffer));
    r.device_completes(513);
    bool status_read = false;
    CHECK(read.poll([&] {
        status_read = true;
        return std::uint8_t{0};
    }) == ReadResult::DeviceError);
    CHECK_FALSE(status_read);
    CHECK_FALSE(read.ready());
    CHECK_FALSE(read.submit(buffer));
}

TEST_CASE("a short successful-status completion cannot publish the previous sector") {
    Ring r;
    SingleSectorRead<kSize> read{r.q};
    const std::array<Buffer, 1> buffer{};
    REQUIRE(read.submit(buffer));
    CHECK(read.poll([] { return std::uint8_t{0}; }) == ReadResult::Pending);
    r.device_completes(513);
    CHECK(read.poll([] { return std::uint8_t{0}; }) == ReadResult::Ok);
    REQUIRE(read.ready());
    REQUIRE(read.submit(buffer));
    r.device_completes(1);
    CHECK(read.poll([] { return std::uint8_t{0}; }) == ReadResult::DeviceError);
    CHECK_FALSE(read.ready());
    CHECK_FALSE(read.submit(buffer));
}

TEST_CASE("an abandoned in-flight read may not reuse its DMA buffers") {
    Ring r;
    SingleSectorRead<kSize> read{r.q};
    const std::array<Buffer, 1> buffer{};
    REQUIRE(read.submit(buffer));
    read.abandon();
    CHECK_FALSE(read.ready());
    CHECK_FALSE(read.submit(buffer));
    CHECK(r.avail.idx == 1);
}

TEST_CASE("a completed device-error request can be retried without publishing stale data") {
    Ring r;
    SingleSectorRead<kSize> read{r.q};
    const std::array<Buffer, 1> buffer{};
    REQUIRE(read.submit(buffer));
    r.device_completes(1);
    CHECK(read.poll([] { return std::uint8_t{1}; }) == ReadResult::DeviceError);
    REQUIRE(read.ready());
    REQUIRE(read.submit(buffer));
    r.device_completes(513);
    CHECK(read.poll([] { return std::uint8_t{0}; }) == ReadResult::Ok);
}

TEST_CASE("a write or flush completes with only its status byte written by the device") {
    Ring r;
    SingleSectorRead<kSize> request{r.q};
    const std::array<Buffer, 1> buffer{};
    REQUIRE(request.submit(buffer, kStatusOnly));
    r.device_completes(1);
    CHECK(request.poll([] { return std::uint8_t{0}; }) == ReadResult::Ok);
    REQUIRE(request.ready());
}

TEST_CASE("a write completion that claims more than its status byte poisons the queue") {
    Ring r;
    SingleSectorRead<kSize> request{r.q};
    const std::array<Buffer, 1> buffer{};
    REQUIRE(request.submit(buffer, kStatusOnly));
    r.device_completes(513);
    CHECK(request.poll([] { return std::uint8_t{0}; }) == ReadResult::DeviceError);
    CHECK_FALSE(request.ready());
}

TEST_CASE("the driver accepts only the read-only and flush block features it understands") {
    const BlockFeatures all = negotiate_block_features(0xFFFF'FFFFU);
    CHECK(all.driver == (kBlockFeatureReadOnly | kBlockFeatureFlush));
    CHECK(all.read_only);
    CHECK(all.flush);
    const BlockFeatures none = negotiate_block_features(0);
    CHECK(none.driver == 0);
    CHECK_FALSE(none.read_only);
    CHECK_FALSE(none.flush);
    const BlockFeatures writable = negotiate_block_features(kBlockFeatureFlush | (1U << 6));
    CHECK(writable.driver == kBlockFeatureFlush);
    CHECK_FALSE(writable.read_only);
}

TEST_CASE("staging is refused while the device may still own the staged sector") {
    std::array<char, 512> sector{};
    sector[0] = 'w';
    aios::user::block::StageRequest r{.offset = 0, .length = 2};
    r.bytes[0] = 'x';
    r.bytes[1] = 'y';
    CHECK(aios::user::block::stage(sector.data(), r, false) == aios::user::block::kDeviceError);
    CHECK(sector[0] == 'w');  // an abandoned write's bytes stay as the device may read them
    CHECK(aios::user::block::stage(sector.data(), r, true) == aios::user::block::kOk);
    CHECK(sector[0] == 'x');
    CHECK(sector[1] == 'y');
    r.offset = 511;
    CHECK(aios::user::block::stage(sector.data(), r, true) == aios::user::block::kBadRequest);
    r = aios::user::block::StageRequest{.offset = 0, .length = 97};
    CHECK(aios::user::block::stage(sector.data(), r, true) == aios::user::block::kBadRequest);
}

TEST_CASE("any write the device no longer owns clears the staged sector, refused or failed too") {
    std::array<char, 512> sector{};
    sector.fill('t');
    aios::user::block::end_write(sector.data(), false);  // the device may still read it
    CHECK(sector[511] == 't');
    aios::user::block::end_write(sector.data(), true);  // done, refused or failed: never reused
    CHECK(std::all_of(sector.begin(), sector.end(), [](char c) { return c == 0; }));
}

TEST_CASE("block protocol checksum uses the standard 64-bit FNV-1a offset basis") {
    const std::array<char, 512> zero{};
    CHECK(aios::user::block::checksum(zero.data(), zero.size()) == 0x7da144b97d054b25ULL);
}

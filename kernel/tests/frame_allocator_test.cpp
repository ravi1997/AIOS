#include "aios/kernel/mm/frame_allocator.hpp"

#include <array>
#include <cstdint>
#include <vector>

#include <doctest/doctest.h>

using aios::kernel::mm::FrameAllocator;
using aios::kernel::mm::kPageSize;
using aios::kernel::mm::MmError;
using aios::kernel::mm::PhysAddr;
using aios::kernel::mm::Region;

namespace {

constexpr std::uint64_t kFrames = 256;  // 1 MiB of "physical memory"

struct Fixture {
    std::array<std::uint64_t, FrameAllocator::words_for(kFrames)> bitmap{};
    FrameAllocator frames{bitmap, kFrames};
};

}  // namespace

TEST_CASE("a new frame allocator has no free frames until regions are added") {
    Fixture f;
    CHECK(f.frames.free_frames() == 0);
    CHECK(f.frames.allocate().error() == MmError::OutOfMemory);
}

TEST_CASE("frames are handed out lowest address first and never frame 0") {
    Fixture f;
    f.frames.add_free(Region{.base = 0, .length = 4 * kPageSize});
    CHECK(f.frames.free_frames() == 3);
    CHECK(f.frames.allocate().value() == PhysAddr{1 * kPageSize});
    CHECK(f.frames.allocate().value() == PhysAddr{2 * kPageSize});
    CHECK(f.frames.allocate().value() == PhysAddr{3 * kPageSize});
    CHECK(f.frames.allocate().error() == MmError::OutOfMemory);
}

TEST_CASE("only whole frames inside a free region become free") {
    Fixture f;
    f.frames.add_free(Region{.base = 0x1800, .length = 0x3000});  // covers frames 2 and 3 fully
    CHECK(f.frames.free_frames() == 2);
    CHECK(f.frames.allocate().value() == PhysAddr{0x2000});
    CHECK(f.frames.allocate().value() == PhysAddr{0x3000});
}

TEST_CASE("reserve wins over add_free for every overlapping frame") {
    Fixture f;
    f.frames.add_free(Region{.base = 0x10000, .length = 8 * kPageSize});
    f.frames.reserve(Region{.base = 0x10800, .length = 0x1000});  // touches frames 0x10 and 0x11
    CHECK(f.frames.free_frames() == 6);
    CHECK(f.frames.allocate().value() == PhysAddr{0x12000});
}

TEST_CASE("add_free after reserve keeps the reservation") {
    Fixture f;
    f.frames.reserve(Region{.base = 0x10000, .length = kPageSize});
    f.frames.add_free(Region{.base = 0x10000, .length = 2 * kPageSize});
    CHECK(f.frames.free_frames() == 1);
    CHECK(f.frames.allocate().value() == PhysAddr{0x11000});
}

TEST_CASE("free rejects frames that allocate() never handed out") {
    Fixture f;
    f.frames.add_free(Region{.base = 0x10000, .length = 4 * kPageSize});
    f.frames.reserve(Region{.base = 0x11000, .length = kPageSize});
    CHECK(f.frames.free(PhysAddr{0x1000}).error() == MmError::NotAllocated);   // never usable
    CHECK(f.frames.free(PhysAddr{0x11000}).error() == MmError::NotAllocated);  // reserved
    CHECK(f.frames.free(PhysAddr{0x12000}).error() == MmError::NotAllocated);  // still free
    CHECK(f.frames.free_frames() == 3);
}

TEST_CASE("a frame reserved while allocated stays in use after it is freed") {
    Fixture f;
    f.frames.add_free(Region{.base = 0x10000, .length = 2 * kPageSize});
    const PhysAddr frame = f.frames.allocate().value();
    REQUIRE(frame == PhysAddr{0x10000});
    f.frames.reserve(Region{.base = frame.value, .length = kPageSize});
    const std::uint64_t free_before = f.frames.free_frames();
    CHECK(f.frames.free(frame).has_value());
    CHECK(f.frames.free_frames() == free_before);
    f.frames.add_free(Region{.base = 0x10000, .length = kPageSize});
    CHECK(f.frames.free_frames() == free_before);
    CHECK(f.frames.allocate().value() == PhysAddr{0x11000});
    CHECK(f.frames.allocate().error() == MmError::OutOfMemory);
    CHECK(f.frames.free(frame).error() == MmError::NotAllocated);
}

TEST_CASE("regions past the end of the bitmap are clipped") {
    Fixture f;
    f.frames.add_free(Region{.base = (kFrames - 2) * kPageSize, .length = 100 * kPageSize});
    CHECK(f.frames.free_frames() == 2);
}

TEST_CASE("free returns a frame, and rejects double frees, misaligned and out-of-range addresses") {
    Fixture f;
    f.frames.add_free(Region{.base = 0, .length = 16 * kPageSize});
    const PhysAddr a = f.frames.allocate().value();
    const std::uint64_t before = f.frames.free_frames();
    CHECK(f.frames.free(a).has_value());
    CHECK(f.frames.free_frames() == before + 1);
    CHECK(f.frames.free(a).error() == MmError::NotAllocated);
    CHECK(f.frames.free(PhysAddr{a.value + 8}).error() == MmError::Misaligned);
    CHECK(f.frames.free(PhysAddr{kFrames * kPageSize}).error() == MmError::OutOfRange);
    CHECK(f.frames.allocate().value() == a);
}

TEST_CASE("allocation order is deterministic across identical runs") {
    auto run = [] {
        Fixture f;
        f.frames.add_free(Region{.base = 0, .length = kFrames * kPageSize});
        std::vector<std::uint64_t> order;
        for (int i = 0; i < 10; ++i) {
            order.push_back(f.frames.allocate().value().value);
        }
        (void)f.frames.free(PhysAddr{order[3]});
        (void)f.frames.free(PhysAddr{order[7]});
        for (int i = 0; i < 3; ++i) {
            order.push_back(f.frames.allocate().value().value);
        }
        return order;
    };
    const auto first = run();
    CHECK(first == run());
    CHECK(first[10] == first[3]);
    CHECK(first[11] == first[7]);
}

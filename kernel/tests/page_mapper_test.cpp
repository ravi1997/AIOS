#include "aios/kernel/mm/page_mapper.hpp"

#include <cstdint>
#include <cstdlib>
#include <memory>

#include <doctest/doctest.h>

#include "aios/kernel/mm/frame_allocator.hpp"

using namespace aios::kernel::mm;

namespace {

// Fake physical memory: a 2 MiB host buffer where physical address p lives at buffer + p.
struct FakeMachine {
    static constexpr std::uint64_t kFrames = 512;
    struct Free {
        void operator()(std::byte* p) const noexcept { std::free(p); }
    };
    std::unique_ptr<std::byte, Free> memory{static_cast<std::byte*>(std::aligned_alloc(kPageSize, kFrames* kPageSize))};
    std::uint64_t bitmap[FrameAllocator::words_for(kFrames)] = {};
    FrameAllocator frames{bitmap, kFrames};

    FakeMachine() { frames.add_free(Region{.base = 0, .length = kFrames * kPageSize}); }

    struct Env {
        FakeMachine* m;
        std::expected<PhysAddr, MmError> allocate_frame() { return m->frames.allocate(); }
        std::uint64_t* table(PhysAddr p) { return reinterpret_cast<std::uint64_t*>(m->memory.get() + p.value); }
    };
    Env env() { return Env{this}; }
};

constexpr std::uint64_t kKernelBase = 0xffffffff80000000;

}  // namespace

TEST_CASE("a fresh address space translates nothing") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    CHECK(space.translate(kKernelBase).error() == MmError::NotMapped);
}

TEST_CASE("map then translate a 4 KiB page, including the offset within the page") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    REQUIRE(space.map(kKernelBase, PhysAddr{0x5000}, PageFlags::Writable).has_value());
    CHECK(space.translate(kKernelBase).value() == PhysAddr{0x5000});
    CHECK(space.translate(kKernelBase + 0x123).value() == PhysAddr{0x5123});
    CHECK(space.translate(kKernelBase + kPageSize).error() == MmError::NotMapped);
}

TEST_CASE("mapping writes the x86-64 permission bits into the leaf entry") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    REQUIRE(space.map(kKernelBase, PhysAddr{0x7000}, PageFlags::NoExecute).has_value());
    const std::uint64_t entry = space.leaf_entry(kKernelBase).value();
    CHECK((entry & 1U) == 1U);   // present
    CHECK((entry & 2U) == 0U);   // read-only
    CHECK((entry >> 63) == 1U);  // no-execute
    CHECK((entry & 0x000ffffffffff000) == 0x7000);
}

TEST_CASE("mapping the same page twice is refused") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    REQUIRE(space.map(kKernelBase, PhysAddr{0x5000}, PageFlags::None).has_value());
    CHECK(space.map(kKernelBase, PhysAddr{0x6000}, PageFlags::None).error() == MmError::AlreadyMapped);
}

TEST_CASE("misaligned and non-canonical addresses are refused") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    CHECK(space.map(kKernelBase + 1, PhysAddr{0x5000}, PageFlags::None).error() == MmError::Misaligned);
    CHECK(space.map(kKernelBase, PhysAddr{0x5001}, PageFlags::None).error() == MmError::Misaligned);
    CHECK(space.map(0x0000800000000000, PhysAddr{0x5000}, PageFlags::None).error() == MmError::NonCanonical);
}

TEST_CASE("physical addresses beyond the 52-bit frame field are refused") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    CHECK(space.map(kKernelBase, PhysAddr{0x8000000000005000}, PageFlags::None).error() == MmError::OutOfRange);
    CHECK(space.map_large(kKernelBase, PhysAddr{0x0010000000000000}, PageFlags::None).error() == MmError::OutOfRange);
    CHECK_FALSE(space.translate(kKernelBase).has_value());
}

TEST_CASE("2 MiB pages map and translate, and need 2 MiB alignment") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    constexpr std::uint64_t kHhdm = 0xffff800000000000;
    REQUIRE(space.map_large(kHhdm, PhysAddr{0x200000}, PageFlags::Writable).has_value());
    CHECK(space.translate(kHhdm + 0x1234).value() == PhysAddr{0x201234});
    CHECK(space.translate(kHhdm + kLargePageSize - 1).value() == PhysAddr{0x3fffff});
    CHECK(space.map_large(kHhdm + kLargePageSize, PhysAddr{0x1000}, PageFlags::None).error() == MmError::Misaligned);
    CHECK(space.map(kHhdm + kPageSize, PhysAddr{0x5000}, PageFlags::None).error() == MmError::AlreadyMapped);
}

TEST_CASE("running out of frames for page tables is reported, not hidden") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    while (m.frames.allocate().has_value()) {
    }
    CHECK(space.map(kKernelBase, PhysAddr{0x5000}, PageFlags::None).error() == MmError::OutOfMemory);
}

TEST_CASE("new page tables are zeroed before use") {
    FakeMachine m;
    // Dirty every frame so a missing memset would show up as stray present bits.
    for (std::uint64_t i = 0; i < FakeMachine::kFrames * kPageSize; ++i) {
        m.memory.get()[i] = std::byte{0xff};
    }
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    REQUIRE(space.map(kKernelBase, PhysAddr{0x5000}, PageFlags::None).has_value());
    CHECK(space.translate(kKernelBase + kPageSize).error() == MmError::NotMapped);
    CHECK(space.translate(0x1000).error() == MmError::NotMapped);
}

TEST_CASE("device memory is mapped uncached") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    REQUIRE(space.map(kKernelBase, PhysAddr{0xfee00000}, PageFlags::Writable | PageFlags::CacheDisable).has_value());
    const std::uint64_t entry = space.leaf_entry(kKernelBase).value();
    CHECK((entry & (1U << 4)) != 0U);  // PCD
    CHECK((entry & 0x000ffffffffff000) == 0xfee00000);
}

TEST_CASE("unmap removes a 4 KiB page and returns what it mapped") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    REQUIRE(space.map(kKernelBase, PhysAddr{0x5000}, PageFlags::None).has_value());
    CHECK(space.unmap(kKernelBase).value() == PhysAddr{0x5000});
    CHECK(space.translate(kKernelBase).error() == MmError::NotMapped);
    CHECK(space.unmap(kKernelBase).error() == MmError::NotMapped);
}

TEST_CASE("user mappings set the user bit on the leaf and on every table above it") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    constexpr std::uint64_t kUserCode = 0x400000;
    REQUIRE(space.map(kUserCode, PhysAddr{0x9000}, PageFlags::User).has_value());
    CHECK(space.user_accessible(kUserCode, false));
    CHECK_FALSE(space.user_accessible(kUserCode, true));  // not writable
    REQUIRE(space.map(kKernelBase, PhysAddr{0xa000}, PageFlags::Writable).has_value());
    CHECK_FALSE(space.user_accessible(kKernelBase, false));
    CHECK_FALSE(space.user_accessible(kUserCode + kPageSize, false));
}

TEST_CASE("a new address space can share the kernel half of another") {
    FakeMachine m;
    auto kernel = PageMapper<FakeMachine::Env>::create(m.env()).value();
    REQUIRE(kernel.map(kKernelBase, PhysAddr{0x5000}, PageFlags::Writable).has_value());
    auto user = PageMapper<FakeMachine::Env>::create(m.env()).value();
    user.share_upper_half(kernel);
    CHECK(user.translate(kKernelBase).value() == PhysAddr{0x5000});
    REQUIRE(user.map(0x400000, PhysAddr{0x9000}, PageFlags::User).has_value());
    CHECK(kernel.translate(0x400000).error() == MmError::NotMapped);  // lower half stays private
}

TEST_CASE("kernel mappings made after sharing appear in every space once the upper half is pre-built") {
    FakeMachine m;
    auto kernel = PageMapper<FakeMachine::Env>::create(m.env()).value();
    REQUIRE(kernel.prebuild_upper_half().has_value());
    auto user = PageMapper<FakeMachine::Env>::create(m.env()).value();
    user.share_upper_half(kernel);
    constexpr std::uint64_t kLate = 0xffff900000000000;  // a root slot nothing had used before
    REQUIRE(kernel.map(kLate, PhysAddr{0x6000}, PageFlags::Writable).has_value());
    CHECK(user.translate(kLate).value() == PhysAddr{0x6000});
}

TEST_CASE("release_lower_half frees user pages and their tables but not the kernel half") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    REQUIRE(space.map(kKernelBase, PhysAddr{0x7000}, PageFlags::Writable).has_value());
    const std::uint64_t before = m.frames.free_frames();
    const PhysAddr code = m.frames.allocate().value();
    const PhysAddr stack = m.frames.allocate().value();
    REQUIRE(space.map(0x400000, code, PageFlags::User).has_value());
    REQUIRE(space.map(0x7fff0000, stack, PageFlags::User | PageFlags::Writable).has_value());
    std::uint64_t released = 0;
    space.release_lower_half([&](PhysAddr p) {
        ++released;
        (void)m.frames.free(p);
    });
    CHECK(released > 2);  // both pages and the tables above them
    CHECK(m.frames.free_frames() == before);
    CHECK(space.translate(0x400000).error() == MmError::NotMapped);
    CHECK(space.translate(kKernelBase).value() == PhysAddr{0x7000});
}

TEST_CASE("release_lower_half leaves borrowed frames to the capability that owns them") {
    FakeMachine m;
    auto space = PageMapper<FakeMachine::Env>::create(m.env()).value();
    const PhysAddr own = m.frames.allocate().value();
    const PhysAddr device = m.frames.allocate().value();
    REQUIRE(space.map(0x400000, own, PageFlags::User).has_value());
    REQUIRE(space.map(0x401000, device, PageFlags::User | PageFlags::Borrowed).has_value());
    bool freed_own = false;
    bool freed_device = false;
    space.release_lower_half([&](PhysAddr p) {
        freed_own = freed_own || p == own;
        freed_device = freed_device || p == device;
    });
    CHECK(freed_own);
    CHECK_FALSE(freed_device);
    CHECK(space.translate(0x401000).error() == MmError::NotMapped);
}

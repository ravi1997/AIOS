// The frame allocator and the capability tables lock themselves (M6.16j1), so any CPU can call
// them without holding the big kernel lock. These tests hammer both from several host threads.

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include <doctest/doctest.h>

#include "aios/kernel/cap/cap_table.hpp"
#include "aios/kernel/mm/frame_allocator.hpp"

using namespace aios::kernel;

namespace {

constexpr int kThreads = 4;
constexpr int kRounds = 4000;

}  // namespace

TEST_CASE("the frame allocator never hands one frame to two CPUs at once") {
    constexpr std::uint64_t kFrames = 64;
    std::array<std::uint64_t, mm::FrameAllocator::words_for(kFrames)> storage{};
    mm::FrameAllocator frames{storage, kFrames};
    frames.add_free(mm::Region{.base = 0, .length = kFrames * mm::kPageSize});
    const std::uint64_t before = frames.free_frames();

    std::array<std::atomic<int>, kFrames> owners{};
    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < kRounds; ++i) {
                auto f = frames.allocate();
                if (!f) {
                    continue;  // all frames briefly taken by the others
                }
                auto& owner = owners[f->value / mm::kPageSize];
                if (owner.fetch_add(1) != 0) {
                    errors.fetch_add(1);
                }
                owner.fetch_sub(1);
                if (!frames.free(*f)) {
                    errors.fetch_add(1);
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    CHECK(errors.load() == 0);
    CHECK(frames.free_frames() == before);
}

TEST_CASE("capability tables stay consistent when spaces change on several CPUs at once") {
    using Tables = cap::CapTables<64, kThreads, 16>;
    auto tables = std::make_unique<Tables>();
    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            const auto space = static_cast<cap::SpaceId>(t);
            const cap::KObject object{.type = cap::KObjectType::Frame, .id = static_cast<std::uint64_t>(t)};
            for (int i = 0; i < kRounds; ++i) {
                auto root = tables->create(space, object, cap::KRights::Read | cap::KRights::Delegate);
                if (!root) {
                    errors.fetch_add(1);
                    continue;
                }
                auto child = tables->attenuate(space, *root, cap::KRights::Read);
                auto view = tables->lookup(space, *root, cap::KRights::Read);
                if (!child || !view || view->object.id != object.id || !tables->remove(space, *root)) {
                    errors.fetch_add(1);
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    CHECK(errors.load() == 0);
    CHECK(tables->used_slots() == 0);
}

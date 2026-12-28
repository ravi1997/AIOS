// The frame allocator and the capability tables lock themselves (M6.16j1), and so does the IPC
// engine (M6.16j2a) and the schedulers (M6.16j2b), so any CPU can call them without holding the
// big kernel lock. These tests
// hammer them from several host threads.

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include <doctest/doctest.h>

#include "aios/kernel/cap/cap_table.hpp"
#include "aios/kernel/ipc/ipc.hpp"
#include "aios/kernel/mm/frame_allocator.hpp"
#include "aios/kernel/sched/cpu_sched.hpp"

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

TEST_CASE("the IPC engine hands every message over once when CPUs use it at the same time") {
    // Each host thread drives its own receiver and sender on its own endpoint; they all share the
    // engine's thread table and ready queue.
    using Engine = ipc::Ipc<2 * kThreads, kThreads>;
    auto engine = std::make_unique<Engine>();
    for (ipc::ThreadId t = 0; t < 2 * kThreads; ++t) {
        REQUIRE(engine->start(t));
    }
    while (engine->pick_next() != ipc::kNoThread) {
    }
    std::atomic<int> errors{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            const auto receiver = static_cast<ipc::ThreadId>(2 * t);
            const auto sender = static_cast<ipc::ThreadId>((2 * t) + 1);
            const auto ep = static_cast<ipc::EndpointId>(t);
            for (int i = 0; i < kRounds; ++i) {
                const auto tag = static_cast<std::uint64_t>((t * kRounds) + i);
                const auto blocked = engine->recv(receiver, ep);
                const auto sent = engine->send(sender, ep, ipc::Message::of(tag, i));
                if (!blocked || *blocked != ipc::Outcome::Blocked || !sent || *sent != ipc::Outcome::Continue ||
                    engine->inbox(receiver).tag != tag || engine->inbox(receiver).sender != sender ||
                    engine->state(receiver) != ipc::ThreadState::Ready) {
                    errors.fetch_add(1);
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    CHECK(errors.load() == 0);
    int ready = 0;
    while (engine->pick_next() != ipc::kNoThread) {
        ++ready;
    }
    CHECK(ready == kThreads);  // each round left the receiver on the ready queue once
}

TEST_CASE("the schedulers keep one CPU's run queue consistent while other CPUs wake and block its threads") {
    // Every thread lives on CPU 0; each host thread wakes and blocks its own threads there while
    // CPU 0 keeps picking, as wake-ups from other CPUs do in the kernel.
    constexpr std::size_t kPerThread = 4;
    using Cpus = sched::CpuSchedulers<kThreads * kPerThread, 2>;
    auto cpus = std::make_unique<Cpus>();
    for (sched::ThreadId t = 0; t < kThreads * kPerThread; ++t) {
        REQUIRE(cpus->configure(t, 0, 1, sched::Budget{.budget = 1'000'000, .period = 1'000'000}));
    }
    std::atomic<bool> done{false};
    std::atomic<int> errors{0};
    std::thread picker([&] {
        while (!done.load()) {
            const sched::ThreadId t = cpus->pick(0, 0);
            if (t != sched::kIdle && t >= kThreads * kPerThread) {
                errors.fetch_add(1);
            }
        }
    });
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int w = 0; w < kThreads; ++w) {
        threads.emplace_back([&, w] {
            for (int i = 0; i < kRounds; ++i) {
                const auto t = static_cast<sched::ThreadId>((static_cast<std::size_t>(w) * kPerThread) +
                                                            (static_cast<std::size_t>(i) % kPerThread));
                if (cpus->make_ready(t) != 0) {
                    errors.fetch_add(1);
                }
                cpus->block(t);
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    done.store(true);
    picker.join();
    CHECK(errors.load() == 0);
    CHECK(cpus->pick(0, 0) == sched::kIdle);  // every thread was blocked again
}

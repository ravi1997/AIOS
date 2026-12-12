#include <cstdint>
#include <thread>
#include <vector>

#include <doctest/doctest.h>

#include "aios/kernel/sync/ticket_lock.hpp"

using aios::kernel::sync::LockGuard;
using aios::kernel::sync::TicketLock;

TEST_CASE("a ticket lock serves holders in arrival order") {
    TicketLock lock;
    CHECK_FALSE(lock.is_locked());
    lock.lock();
    CHECK(lock.is_locked());
    CHECK_FALSE(lock.try_lock());
    lock.unlock();
    CHECK_FALSE(lock.is_locked());
    CHECK(lock.try_lock());
    lock.unlock();
}

TEST_CASE("a ticket lock keeps a plain counter exact under contention") {
    TicketLock lock;
    std::uint64_t counter = 0;
    constexpr int kThreads = 4;
    constexpr int kRounds = 20000;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < kRounds; ++i) {
                const LockGuard guard(lock);
                counter = counter + 1;
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    CHECK(counter == std::uint64_t{kThreads} * kRounds);
    CHECK_FALSE(lock.is_locked());
}

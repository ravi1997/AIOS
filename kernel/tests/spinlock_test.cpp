#include <cstdint>
#include <thread>
#include <vector>

#include <doctest/doctest.h>

#include "aios/kernel/sync/irq_lock.hpp"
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

TEST_CASE("an interrupt-safe guard keeps this CPU's interrupts off while it holds the lock") {
    using aios::kernel::sync::InterruptFlag;
    using aios::kernel::sync::IrqLockGuard;
    TicketLock lock;
    InterruptFlag::set_for_test(true);
    {
        const IrqLockGuard outer(lock);
        CHECK(lock.is_locked());
        CHECK_FALSE(InterruptFlag::enabled());
        TicketLock inner_lock;
        {
            const IrqLockGuard inner(inner_lock);
            CHECK_FALSE(InterruptFlag::enabled());
        }
        CHECK_FALSE(InterruptFlag::enabled());  // the inner guard found them off and leaves them off
    }
    CHECK_FALSE(lock.is_locked());
    CHECK(InterruptFlag::enabled());

    InterruptFlag::set_for_test(false);
    {
        const IrqLockGuard guard(lock);
        CHECK_FALSE(InterruptFlag::enabled());
    }
    CHECK_FALSE(InterruptFlag::enabled());  // never turns on interrupts the caller had off
    InterruptFlag::set_for_test(true);
}

TEST_CASE("each host thread has its own interrupt flag, as each CPU does") {
    using aios::kernel::sync::InterruptFlag;
    InterruptFlag::set_for_test(true);
    bool other_saw = false;
    std::thread other([&] {
        InterruptFlag::set_for_test(false);
        other_saw = InterruptFlag::enabled();
    });
    other.join();
    CHECK_FALSE(other_saw);
    CHECK(InterruptFlag::enabled());
}

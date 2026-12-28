#pragma once

// Interrupt-safe locking (roadmap M6.16j2c). A lock that an interrupt handler may also take must be
// held with interrupts off on its CPU: otherwise the handler can interrupt the holder and spin on
// the lock forever. IrqLockGuard turns this CPU's interrupts off before it takes the lock and puts
// the interrupt flag back as it found it after releasing the lock, so guards nest.
//
// In the kernel (freestanding x86-64) InterruptFlag is the CPU's IF bit. Hosted, each thread stands
// in for a CPU and has its own flag, so tests can check that a lock keeps "interrupts" off.

#include "aios/kernel/sync/ticket_lock.hpp"

namespace aios::kernel::sync {

#if __STDC_HOSTED__ == 0 && defined(__x86_64__)

/// This CPU's interrupt flag (RFLAGS.IF).
struct InterruptFlag {
    [[nodiscard]] static bool enabled() noexcept {
        unsigned long flags = 0;
        asm volatile("pushfq; popq %0" : "=r"(flags)::"memory");
        return (flags & (1UL << 9U)) != 0;
    }
    /// Turns interrupts off and says whether they were on.
    [[nodiscard]] static bool save_and_disable() noexcept {
        const bool was_on = enabled();
        asm volatile("cli" ::: "memory");
        return was_on;
    }
    static void restore(bool was_on) noexcept {
        if (was_on) {
            asm volatile("sti" ::: "memory");
        }
    }
};

#else

/// A hosted stand-in: one flag per host thread, on until a test turns it off.
struct InterruptFlag {
    [[nodiscard]] static bool enabled() noexcept { return flag(); }
    [[nodiscard]] static bool save_and_disable() noexcept {
        const bool was_on = flag();
        flag() = false;
        return was_on;
    }
    static void restore(bool was_on) noexcept {
        if (was_on) {
            flag() = true;
        }
    }
    static void set_for_test(bool on) noexcept { flag() = on; }

private:
    static bool& flag() noexcept {
        thread_local bool on = true;
        return on;
    }
};

#endif

/// Holds `lock` with this CPU's interrupts off for the rest of the scope.
class IrqLockGuard {
public:
    explicit IrqLockGuard(TicketLock& lock) noexcept
        : lock_(lock), interrupts_were_on_(InterruptFlag::save_and_disable()) {
        lock_.lock();
    }
    IrqLockGuard(const IrqLockGuard&) = delete;
    IrqLockGuard& operator=(const IrqLockGuard&) = delete;
    IrqLockGuard(IrqLockGuard&&) = delete;
    IrqLockGuard& operator=(IrqLockGuard&&) = delete;
    ~IrqLockGuard() {
        lock_.unlock();
        InterruptFlag::restore(interrupts_were_on_);
    }

private:
    TicketLock& lock_;
    bool interrupts_were_on_;
};

}  // namespace aios::kernel::sync

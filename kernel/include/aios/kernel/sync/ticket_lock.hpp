#pragma once

// A fair spin lock for kernel state shared between processors. Waiters take a ticket and are served
// in arrival order, so no processor can be starved by a faster one. Hardware-free; hosted-tested.

#include <atomic>
#include <cstdint>

namespace aios::kernel::sync {

class TicketLock {
public:
    TicketLock() noexcept = default;
    TicketLock(const TicketLock&) = delete;
    TicketLock& operator=(const TicketLock&) = delete;
    TicketLock(TicketLock&&) = delete;
    TicketLock& operator=(TicketLock&&) = delete;
    ~TicketLock() = default;

    void lock() noexcept {
        const std::uint32_t ticket = next_.fetch_add(1, std::memory_order_relaxed);
        while (serving_.load(std::memory_order_acquire) != ticket) {
            pause();
        }
    }

    /// Takes the lock only if nobody holds or waits for it.
    bool try_lock() noexcept {
        std::uint32_t serving = serving_.load(std::memory_order_relaxed);
        return next_.compare_exchange_strong(serving, serving + 1, std::memory_order_acquire,
                                             std::memory_order_relaxed);
    }

    void unlock() noexcept { serving_.store(serving_.load(std::memory_order_relaxed) + 1, std::memory_order_release); }

    [[nodiscard]] bool is_locked() const noexcept {
        return next_.load(std::memory_order_relaxed) != serving_.load(std::memory_order_relaxed);
    }

private:
    static void pause() noexcept {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }

    std::atomic<std::uint32_t> next_{0};
    std::atomic<std::uint32_t> serving_{0};
};

/// Holds a lock for the rest of the scope.
class LockGuard {
public:
    explicit LockGuard(TicketLock& lock) noexcept : lock_(lock) { lock_.lock(); }
    LockGuard(const LockGuard&) = delete;
    LockGuard& operator=(const LockGuard&) = delete;
    LockGuard(LockGuard&&) = delete;
    LockGuard& operator=(LockGuard&&) = delete;
    ~LockGuard() { lock_.unlock(); }

private:
    TicketLock& lock_;
};

}  // namespace aios::kernel::sync

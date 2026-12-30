#pragma once

// One-shot timeouts for the Timeout system call (roadmap M14.9a): each slot (one per thread) holds at
// most one deadline in kernel ticks; when it passes the kernel notifies the slot's endpoint with its
// bits, so a thread blocked in Wait wakes up although the event it waited for never came. Arming a
// slot again replaces its timeout. Hardware-free (the caller passes the tick count), so tested hosted.

#include <array>
#include <cstddef>
#include <cstdint>

#include "aios/kernel/sync/irq_lock.hpp"
#include "aios/kernel/sync/ticket_lock.hpp"

namespace aios::kernel::time {

/// Ticks to wait for at least `ms` milliseconds at `tick_hz`: rounded up, plus one for the tick in
/// progress when the timeout is armed. Saturates instead of wrapping.
constexpr std::uint64_t ticks_for_ms(std::uint64_t ms, std::uint64_t tick_hz) noexcept {
    if (tick_hz != 0 && ms > (UINT64_MAX - 999) / tick_hz) {
        return UINT64_MAX;
    }
    const std::uint64_t ticks = (ms * tick_hz + 999) / 1000;
    return ticks == UINT64_MAX ? ticks : ticks + 1;
}

template <std::size_t N>
class Timeouts {
public:
    /// Arms `slot` to notify `endpoint` with `bits` once the tick count reaches `deadline`,
    /// replacing what the slot held. False for a slot out of range or no bits.
    bool arm(std::size_t slot, std::uint32_t endpoint, std::uint64_t bits, std::uint64_t deadline) noexcept {
        if (slot >= N || bits == 0) {
            return false;
        }
        const sync::IrqLockGuard guard{lock_};
        slots_[slot] = Slot{.deadline = deadline, .bits = bits, .endpoint = endpoint, .armed = true};
        return true;
    }

    /// Drops `slot`'s timeout, if any (a thread's when it exits).
    void cancel(std::size_t slot) noexcept {
        if (slot >= N) {
            return;
        }
        const sync::IrqLockGuard guard{lock_};
        slots_[slot].armed = false;
    }

    [[nodiscard]] bool any_armed() const noexcept {
        const sync::IrqLockGuard guard{lock_};
        for (const Slot& s : slots_) {
            if (s.armed) {
                return true;
            }
        }
        return false;
    }

    /// Disarms every timeout due at `now` and calls `notify(endpoint, bits)` for each, in slot order,
    /// after releasing the table's lock (so `notify` may take other locks or arm again).
    template <class Notify>
    void expire(std::uint64_t now, Notify&& notify) noexcept {
        std::array<Slot, N> due{};
        std::size_t count = 0;
        {
            const sync::IrqLockGuard guard{lock_};
            for (Slot& s : slots_) {
                if (s.armed && s.deadline <= now) {
                    due[count++] = s;
                    s.armed = false;
                }
            }
        }
        for (std::size_t i = 0; i < count; ++i) {
            notify(due[i].endpoint, due[i].bits);
        }
    }

private:
    struct Slot {
        std::uint64_t deadline = 0;
        std::uint64_t bits = 0;
        std::uint32_t endpoint = 0;
        bool armed = false;
    };
    mutable sync::TicketLock lock_;
    std::array<Slot, N> slots_{};
};

}  // namespace aios::kernel::time

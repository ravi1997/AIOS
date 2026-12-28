#pragma once

// One Scheduler per CPU. Every thread has a home CPU, set with its scheduling parameters, and only
// that CPU picks it, so CPUs never contend for a thread and each CPU's schedule replays on its own.
// A thread changes CPU only while it is not ready: it is never on two run queues, and a running
// thread is never pulled from under the CPU that runs it. make_ready names the home CPU so the
// caller can wake that CPU when it is not the caller's own. Header-only, fixed capacity.
//
// The schedulers lock themselves (roadmap M6.16j2b): every public call holds one TicketLock, so a
// CPU may wake or block a thread homed on another CPU while that CPU picks. The IPC engine calls
// make_ready and block while it holds its own lock, so the lock order is IPC engine, then
// scheduler; nothing here calls out while holding this lock. One lock for all CPUs keeps a thread's
// home and its run queue consistent when configure moves it; per-CPU locks can come later if it
// shows up in profiles. The lock is held with this CPU's interrupts off (sync::IrqLockGuard, roadmap
// M6.16j2c1), since interrupt handlers wake threads through the IPC engine.

#include <array>
#include <cstddef>
#include <cstdint>

#include "aios/kernel/sched/sched.hpp"
#include "aios/kernel/sync/irq_lock.hpp"

namespace aios::kernel::sched {

using CpuId = std::uint32_t;
inline constexpr CpuId kNoCpu = 0xFFFFFFFF;

template <std::size_t MaxThreads, std::size_t MaxCpus>
class CpuSchedulers {
public:
    CpuSchedulers() noexcept { home_.fill(kNoCpu); }

    /// Homes thread `t` on `cpu` with a priority and budget (a fresh period starting at `now`).
    /// Refused for an unknown CPU or thread, a zero period, or a thread that is ready elsewhere.
    bool configure(ThreadId t, CpuId cpu, Priority priority, Budget budget, Tick now = 0) noexcept {
        const sync::IrqLockGuard guard{lock_};
        if (t >= MaxThreads || cpu >= MaxCpus || budget.period == 0) {
            return false;
        }
        if (home_[t] != kNoCpu && home_[t] != cpu && ready_[t]) {
            return false;
        }
        home_[t] = cpu;
        cpus_[cpu].configure(t, priority, budget, now);
        return true;
    }

    /// Queues `t` on its home CPU and returns that CPU, or kNoCpu for an unconfigured thread.
    CpuId make_ready(ThreadId t) noexcept {
        const sync::IrqLockGuard guard{lock_};
        const CpuId cpu = home_of(t);
        if (cpu != kNoCpu) {
            ready_[t] = true;
            cpus_[cpu].make_ready(t);
        }
        return cpu;
    }

    void block(ThreadId t) noexcept {
        const sync::IrqLockGuard guard{lock_};
        const CpuId cpu = home_of(t);
        if (cpu != kNoCpu) {
            ready_[t] = false;
            cpus_[cpu].block(t);
        }
    }

    /// The thread `cpu` should run at `now`, or kIdle.
    ThreadId pick(CpuId cpu, Tick now) noexcept {
        const sync::IrqLockGuard guard{lock_};
        return cpu < MaxCpus ? cpus_[cpu].pick(now) : kIdle;
    }

    void charge(ThreadId t, Tick ticks, Tick now) noexcept {
        const sync::IrqLockGuard guard{lock_};
        if (const CpuId cpu = home_of(t); cpu != kNoCpu) {
            cpus_[cpu].charge(t, ticks, now);
        }
    }

    bool should_preempt(CpuId cpu, ThreadId current, Tick now) noexcept {
        const sync::IrqLockGuard guard{lock_};
        return cpu < MaxCpus && cpus_[cpu].should_preempt(current, now);
    }

    [[nodiscard]] CpuId home(ThreadId t) const noexcept {
        const sync::IrqLockGuard guard{lock_};
        return home_of(t);
    }

    [[nodiscard]] Tick remaining(ThreadId t) const noexcept {
        const sync::IrqLockGuard guard{lock_};
        const CpuId cpu = home_of(t);
        return cpu != kNoCpu ? cpus_[cpu].remaining(t) : 0;
    }

private:
    [[nodiscard]] CpuId home_of(ThreadId t) const noexcept { return t < MaxThreads ? home_[t] : kNoCpu; }

    std::array<Scheduler<MaxThreads>, MaxCpus> cpus_{};
    std::array<CpuId, MaxThreads> home_{};
    std::array<bool, MaxThreads> ready_{};
    mutable sync::TicketLock lock_;
};

}  // namespace aios::kernel::sched

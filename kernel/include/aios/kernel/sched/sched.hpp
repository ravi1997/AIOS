#pragma once

// Scheduling contexts, in the spirit of seL4 MCS: CPU time is a budget that a thread holds, not a
// share it is entitled to. Each thread has a priority and a periodic budget: it may run `budget`
// ticks in every `period` ticks, and a depleted thread is not eligible until its next period
// starts. The highest-priority eligible thread runs; equal priorities take turns in arrival order,
// and a thread that depletes its budget goes to the back of the line. All time is in ticks and
// every choice depends only on the calls made, so a schedule can be replayed exactly.
// Header-only, fixed capacity, no allocation. The kernel binds threads to scheduling contexts through
// SchedContext capabilities (domain.cpp).

#include <array>
#include <cstddef>
#include <cstdint>

namespace aios::kernel::sched {

using ThreadId = std::uint32_t;
using Tick = std::uint64_t;
using Priority = std::uint8_t;  // higher runs first
inline constexpr ThreadId kIdle = 0xFFFFFFFF;

struct Budget {
    Tick budget = 0;  // ticks of CPU per period
    Tick period = 1;
};

template <std::size_t MaxThreads>
class Scheduler {
public:
    /// Gives thread `t` a priority and a budget; its first period starts at `now` with a full budget.
    void configure(ThreadId t, Priority priority, Budget budget, Tick now = 0) noexcept {
        if (t >= MaxThreads || budget.period == 0) {
            return;
        }
        Entry& e = entries_[t];
        e.configured = true;
        e.priority = priority;
        e.budget = budget;
        e.remaining = budget.budget;
        e.period_start = now;
    }

    void make_ready(ThreadId t) noexcept {
        if (t >= MaxThreads || entries_[t].ready) {
            return;
        }
        entries_[t].ready = true;
        ready_[ready_count_++] = t;
    }

    void block(ThreadId t) noexcept {
        if (t >= MaxThreads || !entries_[t].ready) {
            return;
        }
        entries_[t].ready = false;
        remove(t);
    }

    /// The thread to run at `now`, or kIdle. Does not dequeue it.
    ThreadId pick(Tick now) noexcept {
        refresh_all(now);
        ThreadId best = kIdle;
        for (std::size_t i = 0; i < ready_count_; ++i) {
            const ThreadId t = ready_[i];
            const Entry& e = entries_[t];
            if (!e.configured || e.remaining == 0) {
                continue;
            }
            if (best == kIdle || e.priority > entries_[best].priority) {
                best = t;
            }
        }
        return best;
    }

    /// Charges `ticks` of CPU to `t`, which ran until `now`. A thread that runs out moves to the
    /// back of the ready line.
    void charge(ThreadId t, Tick ticks, Tick now) noexcept {
        if (t >= MaxThreads || !entries_[t].configured) {
            return;
        }
        Entry& e = entries_[t];
        refresh(e, now >= ticks ? now - ticks : 0);  // the ticks belong to the period they started in
        e.remaining = ticks >= e.remaining ? 0 : e.remaining - ticks;
        if (e.remaining == 0 && e.ready) {
            remove(t);
            ready_[ready_count_++] = t;
        }
    }

    /// True when `current` should stop now: it is out of budget, or pick() prefers another thread of
    /// higher or equal priority (an equal one is ahead of `current` because `current` went to the back
    /// of the line when its budget ran out).
    bool should_preempt(ThreadId current, Tick now) noexcept {
        if (current >= MaxThreads) {
            return pick(now) != kIdle;
        }
        refresh_all(now);
        if (entries_[current].remaining == 0) {
            return true;
        }
        const ThreadId best = pick(now);
        return best != kIdle && best != current && entries_[best].priority >= entries_[current].priority;
    }

    [[nodiscard]] Tick remaining(ThreadId t) const noexcept { return t < MaxThreads ? entries_[t].remaining : 0; }

private:
    struct Entry {
        bool configured = false;
        bool ready = false;
        Priority priority = 0;
        Budget budget;
        Tick remaining = 0;
        Tick period_start = 0;
    };

    static void refresh(Entry& e, Tick now) noexcept {
        if (!e.configured || now < e.period_start + e.budget.period) {
            return;
        }
        const Tick periods = (now - e.period_start) / e.budget.period;
        e.period_start += periods * e.budget.period;
        e.remaining = e.budget.budget;
    }

    void refresh_all(Tick now) noexcept {
        for (Entry& e : entries_) {
            refresh(e, now);
        }
    }

    void remove(ThreadId t) noexcept {
        std::size_t out = 0;
        for (std::size_t i = 0; i < ready_count_; ++i) {
            if (ready_[i] != t) {
                ready_[out++] = ready_[i];
            }
        }
        ready_count_ = out;
    }

    std::array<Entry, MaxThreads> entries_{};
    std::array<ThreadId, MaxThreads> ready_{};  // arrival order
    std::size_t ready_count_ = 0;
};

}  // namespace aios::kernel::sched

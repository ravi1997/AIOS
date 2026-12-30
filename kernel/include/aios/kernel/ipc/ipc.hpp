#pragma once

// Synchronous IPC between threads, rendezvous style: a message moves only when a sender and a
// receiver meet at an endpoint, so the kernel never buffers messages. Messages are copied, never
// shared. `call` sends and then waits for the one reply the receiver owes; `reply` is non-blocking.
// Every queue is FIFO and the ready queue is FIFO, so for a given sequence of operations the
// resulting schedule is always the same (replay).
//
// Notifications are the one exception to rendezvous: the kernel (for example an interrupt handler)
// sets bits on an endpoint without blocking. A receiver waiting there is woken with a message
// tagged kNotificationTag carrying the bits as a uint64_t and no sender; otherwise the bits
// accumulate and the next receive takes them before any queued sender.
//
// This is the kernel-independent core: thread ids, endpoint ids and kernel-side message buffers.
// The system call layer copies user memory in and out, and checks Send/Receive capabilities before
// calling it. Header-only, fixed capacity, no allocation.
//
// The engine locks itself (roadmap M6.16j2a): every public call holds its TicketLock, so CPUs may
// use it at the same time. The ready queue's push and remove run under that lock, so a kernel
// scheduler plugged in as ReadyQueue nests its own lock inside this one. notify runs in interrupt
// handlers, so the lock is held with this CPU's interrupts off (sync::IrqLockGuard, roadmap
// M6.16j2c1): a handler can never interrupt the holder on its own CPU and spin on the lock.

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <type_traits>

#include "aios/kernel/sync/irq_lock.hpp"

namespace aios::kernel::ipc {

using ThreadId = std::uint32_t;
using EndpointId = std::uint32_t;
inline constexpr ThreadId kNoThread = 0xFFFFFFFF;
inline constexpr std::uint64_t kNotificationTag = 0xFFFF'0000'0000'0001;

/// A fixed-size typed message. `tag` names the payload's type (a schema id agreed by both sides).
struct Message {
    static constexpr std::size_t kMaxPayload = 112;

    std::uint64_t tag = 0;
    ThreadId sender = kNoThread;  // filled in by the kernel, never by the sender
    std::uint32_t length = 0;
    std::array<std::byte, kMaxPayload> data{};

    template <class T>
    static Message of(std::uint64_t tag, const T& value) noexcept {
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= kMaxPayload);
        Message m;
        m.tag = tag;
        m.length = sizeof(T);
        __builtin_memcpy(m.data.data(), &value, sizeof(T));
        return m;
    }

    /// The payload as `T`, only if the tag and the length both match.
    template <class T>
    [[nodiscard]] std::optional<T> as(std::uint64_t expected_tag) const noexcept {
        static_assert(std::is_trivially_copyable_v<T> && std::is_default_constructible_v<T> &&
                      sizeof(T) <= kMaxPayload);
        if (tag != expected_tag || length != sizeof(T)) {
            return std::nullopt;
        }
        T value{};
        __builtin_memcpy(&value, data.data(), sizeof(T));
        return value;
    }
};
static_assert(sizeof(Message) == 128);

enum class ThreadState : std::uint8_t { Inactive, Ready, SendBlocked, RecvBlocked, ReplyBlocked, Dead };

enum class Outcome : std::uint8_t { Continue, Blocked };

enum class IpcError : std::uint8_t {
    None,
    InvalidThread,
    InvalidEndpoint,
    NotRunnable,
    NoCaller,
    ReplyPending,
    PeerDied,
};

/// FIFO of thread ids with O(n) removal; n is small and bounded. Also the default ready queue.
template <std::size_t Capacity>
struct FifoQueue {
    std::array<ThreadId, Capacity> ids{};
    std::size_t size = 0;

    [[nodiscard]] bool empty() const noexcept { return size == 0; }
    void push(ThreadId t) noexcept { ids[size++] = t; }
    ThreadId pop() noexcept {
        const ThreadId t = ids[0];
        for (std::size_t i = 1; i < size; ++i) {
            ids[i - 1] = ids[i];
        }
        --size;
        return t;
    }
    void remove(ThreadId t) noexcept {
        std::size_t out = 0;
        for (std::size_t i = 0; i < size; ++i) {
            if (ids[i] != t) {
                ids[out++] = ids[i];
            }
        }
        size = out;
    }
};

/// `ReadyQueue` receives every wake-up (push) and block (remove); the kernel plugs its scheduler in
/// here, tests use the FIFO default. pick_next() pops from it.
template <std::size_t MaxThreads, std::size_t MaxEndpoints, class ReadyQueue = FifoQueue<MaxThreads>>
class Ipc {
public:
    /// Makes an inactive thread ready.
    std::expected<void, IpcError> start(ThreadId t) noexcept {
        const sync::IrqLockGuard guard{lock_};
        if (t >= MaxThreads) {
            return std::unexpected(IpcError::InvalidThread);
        }
        if (threads_[t].state != ThreadState::Inactive) {
            return std::unexpected(IpcError::NotRunnable);
        }
        threads_[t] = Thread{};
        make_ready(t);
        return {};
    }

    /// Frees the slot of a dead thread so that start() can use it for a new one.
    std::expected<void, IpcError> reclaim(ThreadId t) noexcept {
        const sync::IrqLockGuard guard{lock_};
        if (t >= MaxThreads) {
            return std::unexpected(IpcError::InvalidThread);
        }
        if (threads_[t].state != ThreadState::Dead) {
            return std::unexpected(IpcError::NotRunnable);
        }
        threads_[t] = Thread{};
        return {};
    }

    /// Removes and returns the first ready thread, or kNoThread.
    ThreadId pick_next() noexcept {
        const sync::IrqLockGuard guard{lock_};
        if (ready_.empty()) {
            return kNoThread;
        }
        return ready_.pop();
    }

    std::expected<Outcome, IpcError> send(ThreadId t, EndpointId ep, const Message& m) noexcept {
        const sync::IrqLockGuard guard{lock_};
        return send_impl(t, ep, m, false);
    }

    std::expected<Outcome, IpcError> call(ThreadId t, EndpointId ep, const Message& m) noexcept {
        const sync::IrqLockGuard guard{lock_};
        return send_impl(t, ep, m, true);
    }

    std::expected<Outcome, IpcError> recv(ThreadId t, EndpointId ep) noexcept {
        const sync::IrqLockGuard guard{lock_};
        if (const IpcError e = check(t, ep); e != IpcError::None) {
            return std::unexpected(e);
        }
        Thread& self = threads_[t];
        if (self.reply_to != kNoThread) {
            return std::unexpected(IpcError::ReplyPending);
        }
        self.result = IpcError::None;
        if (Endpoint& e = endpoints_[ep]; e.pending != 0) {
            self.inbox = notification(e.pending);
            e.pending = 0;
            return Outcome::Continue;
        }
        if (!endpoints_[ep].senders.empty()) {
            take_from(t, endpoints_[ep].senders.pop());
            return Outcome::Continue;
        }
        block(t, ThreadState::RecvBlocked);
        endpoints_[ep].receivers.push(t);
        return Outcome::Blocked;
    }

    /// Waits for notifications only: takes the pending bits at once, or blocks until notify. Unlike
    /// recv it never takes a message from a sender, so a server that owes a reply may use it (for
    /// example to wait for its device's interrupt while a client waits for the result).
    std::expected<Outcome, IpcError> wait(ThreadId t, EndpointId ep) noexcept {
        const sync::IrqLockGuard guard{lock_};
        if (const IpcError e = check(t, ep); e != IpcError::None) {
            return std::unexpected(e);
        }
        threads_[t].result = IpcError::None;
        if (Endpoint& e = endpoints_[ep]; e.pending != 0) {
            threads_[t].inbox = notification(e.pending);
            e.pending = 0;
            return Outcome::Continue;
        }
        block(t, ThreadState::RecvBlocked);
        endpoints_[ep].waiters.push(t);
        return Outcome::Blocked;
    }

    /// Sets `bits` on endpoint `ep` without blocking: wakes the first thread in wait, else the first
    /// waiting receiver, with them, or keeps them for the next one. Safe to call from an interrupt
    /// handler on this CPU.
    void notify(EndpointId ep, std::uint64_t bits) noexcept {
        const sync::IrqLockGuard guard{lock_};
        if (ep >= MaxEndpoints || bits == 0) {
            return;
        }
        Endpoint& e = endpoints_[ep];
        e.pending |= bits;
        if (e.waiters.empty() && e.receivers.empty()) {
            return;
        }
        const ThreadId r = e.waiters.empty() ? e.receivers.pop() : e.waiters.pop();
        threads_[r].inbox = notification(e.pending);
        e.pending = 0;
        make_ready(r);
    }

    std::expected<void, IpcError> reply(ThreadId t, const Message& m) noexcept {
        const sync::IrqLockGuard guard{lock_};
        if (t >= MaxThreads) {
            return std::unexpected(IpcError::InvalidThread);
        }
        Thread& self = threads_[t];
        if (self.state != ThreadState::Ready) {
            return std::unexpected(IpcError::NotRunnable);
        }
        if (self.reply_to == kNoThread) {
            return std::unexpected(IpcError::NoCaller);
        }
        Thread& caller = threads_[self.reply_to];
        caller.inbox = m;
        caller.inbox.sender = t;
        caller.result = IpcError::None;
        make_ready(self.reply_to);
        self.reply_to = kNoThread;
        return {};
    }

    /// Ends a thread: takes it off every queue, wakes a caller it owed a reply with PeerDied, and
    /// wakes threads waiting for its reply with PeerDied.
    void exit(ThreadId t) noexcept {
        const sync::IrqLockGuard guard{lock_};
        if (t >= MaxThreads || threads_[t].state == ThreadState::Inactive || threads_[t].state == ThreadState::Dead) {
            return;
        }
        ready_.remove(t);
        for (auto& ep : endpoints_) {
            ep.senders.remove(t);
            ep.receivers.remove(t);
            ep.waiters.remove(t);
        }
        Thread& self = threads_[t];
        if (self.reply_to != kNoThread) {
            wake_with_error(self.reply_to);
        }
        for (ThreadId other = 0; other < MaxThreads; ++other) {
            Thread& o = threads_[other];
            if (o.state == ThreadState::ReplyBlocked && o.waiting_on == t) {
                wake_with_error(other);
            }
            if (o.reply_to == t) {
                o.reply_to = kNoThread;
            }
        }
        self = Thread{};
        self.state = ThreadState::Dead;
    }

    [[nodiscard]] ThreadState state(ThreadId t) const noexcept {
        const sync::IrqLockGuard guard{lock_};
        return t < MaxThreads ? threads_[t].state : ThreadState::Inactive;
    }
    /// True while a thread waits on `ep` in recv or wait (false for an unknown endpoint).
    [[nodiscard]] bool has_receivers(EndpointId ep) const noexcept {
        const sync::IrqLockGuard guard{lock_};
        return ep < MaxEndpoints && (!endpoints_[ep].receivers.empty() || !endpoints_[ep].waiters.empty());
    }
    [[nodiscard]] Message inbox(ThreadId t) const noexcept {
        const sync::IrqLockGuard guard{lock_};
        return threads_[t].inbox;
    }
    [[nodiscard]] IpcError result(ThreadId t) const noexcept {
        const sync::IrqLockGuard guard{lock_};
        return threads_[t].result;
    }

private:
    struct Thread {
        ThreadState state = ThreadState::Inactive;
        bool is_call = false;
        ThreadId reply_to = kNoThread;    // caller this thread owes a reply
        ThreadId waiting_on = kNoThread;  // server this thread waits for a reply from
        IpcError result = IpcError::None;
        Message outbox;
        Message inbox;
    };

    struct Endpoint {
        FifoQueue<MaxThreads> senders;
        FifoQueue<MaxThreads> receivers;
        FifoQueue<MaxThreads> waiters;  // in wait: notifications only
        std::uint64_t pending = 0;      // notification bits nobody has received yet
    };

    static Message notification(std::uint64_t bits) noexcept {
        Message m = Message::of(kNotificationTag, bits);
        m.sender = kNoThread;
        return m;
    }

    [[nodiscard]] IpcError check(ThreadId t, EndpointId ep) const noexcept {
        if (t >= MaxThreads) {
            return IpcError::InvalidThread;
        }
        if (threads_[t].state != ThreadState::Ready) {
            return IpcError::NotRunnable;
        }
        if (ep >= MaxEndpoints) {
            return IpcError::InvalidEndpoint;
        }
        return IpcError::None;
    }

    std::expected<Outcome, IpcError> send_impl(ThreadId t, EndpointId ep, const Message& m, bool is_call) noexcept {
        if (const IpcError e = check(t, ep); e != IpcError::None) {
            return std::unexpected(e);
        }
        Thread& self = threads_[t];
        self.outbox = m;
        self.outbox.sender = t;
        self.is_call = is_call;
        self.result = IpcError::None;
        if (!endpoints_[ep].receivers.empty()) {
            const ThreadId r = endpoints_[ep].receivers.pop();
            take_from(r, t);
            make_ready(r);
            return is_call ? Outcome::Blocked : Outcome::Continue;
        }
        block(t, ThreadState::SendBlocked);
        endpoints_[ep].senders.push(t);
        return Outcome::Blocked;
    }

    /// Receiver `r` takes sender `s`'s message. A plain sender becomes ready; a caller waits for the reply.
    void take_from(ThreadId r, ThreadId s) noexcept {
        Thread& sender = threads_[s];
        threads_[r].inbox = sender.outbox;
        if (sender.is_call) {
            threads_[r].reply_to = s;
            block(s, ThreadState::ReplyBlocked);
            sender.waiting_on = r;
        } else {
            make_ready(s);
        }
    }

    void block(ThreadId t, ThreadState why) noexcept {
        ready_.remove(t);
        threads_[t].state = why;
    }

    void make_ready(ThreadId t) noexcept {
        Thread& th = threads_[t];
        if (th.state != ThreadState::Ready) {
            th.state = ThreadState::Ready;
            th.waiting_on = kNoThread;
            ready_.remove(t);
            ready_.push(t);
        }
    }

    void wake_with_error(ThreadId t) noexcept {
        threads_[t].inbox = Message{};
        threads_[t].result = IpcError::PeerDied;
        for (auto& ep : endpoints_) {
            ep.senders.remove(t);
        }
        make_ready(t);
    }

    std::array<Thread, MaxThreads> threads_{};
    std::array<Endpoint, MaxEndpoints> endpoints_{};
    ReadyQueue ready_;
    mutable sync::TicketLock lock_;
};

}  // namespace aios::kernel::ipc

#pragma once

// System calls for user programs (numbers and errors in aios/kernel/syscall.hpp). Freestanding:
// no libc, no heap, no writable globals.

#include <cstddef>
#include <cstdint>

#include "aios/kernel/ipc/ipc.hpp"
#include "aios/kernel/syscall.hpp"

namespace aios::user {

using kernel::sys::Number;
using kernel::sys::SysError;

inline std::uint64_t syscall(Number n, std::uint64_t a0 = 0, std::uint64_t a1 = 0, std::uint64_t a2 = 0) noexcept {
    std::uint64_t rax = static_cast<std::uint64_t>(n);
    asm volatile("syscall" : "+a"(rax), "+D"(a0), "+S"(a1), "+d"(a2) : : "rcx", "r11", "r8", "r9", "r10", "memory");
    return rax;
}

[[noreturn]] inline void exit(std::uint64_t status) noexcept {
    (void)syscall(Number::Exit, status);
    __builtin_unreachable();
}

inline SysError debug_write(std::uint64_t console, const char* text, std::size_t len) noexcept {
    return static_cast<SysError>(syscall(Number::DebugWrite, console, reinterpret_cast<std::uint64_t>(text), len));
}

template <std::size_t N>
SysError print(std::uint64_t console, const char (&text)[N]) noexcept {
    return debug_write(console, text, N - 1);
}

inline SysError map_frame(std::uint64_t frame, std::uint64_t virt) noexcept {
    return static_cast<SysError>(syscall(Number::MapFrame, frame, virt));
}

inline SysError frame_address(std::uint64_t frame, std::uint64_t& phys) noexcept {
    return static_cast<SysError>(syscall(Number::FrameAddress, frame, reinterpret_cast<std::uint64_t>(&phys)));
}

/// Reads the kernel's clock: nanoseconds since boot, which never decrease, and the wall time.
inline SysError clock(kernel::sys::ClockReading& out) noexcept {
    return static_cast<SysError>(syscall(Number::Clock, reinterpret_cast<std::uint64_t>(&out)));
}

/// Reads a byte from the port that IoPort capability `port` names (needs Read).
inline SysError port_in(std::uint64_t port, std::uint64_t& value) noexcept {
    return static_cast<SysError>(syscall(Number::PortIn, port, reinterpret_cast<std::uint64_t>(&value)));
}

/// Writes a byte to the port that IoPort capability `port` names (needs Write).
inline SysError port_out(std::uint64_t port, std::uint64_t value) noexcept {
    return static_cast<SysError>(syscall(Number::PortOut, port, value));
}

using kernel::ipc::Message;

/// Waits for a message on `endpoint` (needs Receive).
inline SysError recv(std::uint64_t endpoint, Message& out) noexcept {
    return static_cast<SysError>(syscall(Number::Recv, endpoint, reinterpret_cast<std::uint64_t>(&out)));
}

/// Arms this thread's one timeout: after at least `ms` milliseconds the kernel notifies `endpoint`
/// (on which the caller holds Receive) with `bits`. Arming again replaces it; bits 0 cancels it.
inline SysError timeout(std::uint64_t endpoint, std::uint64_t bits, std::uint64_t ms) noexcept {
    return static_cast<SysError>(syscall(Number::Timeout, endpoint, bits, ms));
}

/// Waits for notifications on `endpoint` (needs Receive), even while a reply is owed.
inline SysError wait(std::uint64_t endpoint, Message& out) noexcept {
    return static_cast<SysError>(syscall(Number::Wait, endpoint, reinterpret_cast<std::uint64_t>(&out)));
}

/// Sends a one-way message (needs Send) and waits until the receiver takes it.
inline SysError send(std::uint64_t endpoint, const Message& m) noexcept {
    return static_cast<SysError>(syscall(Number::Send, endpoint, reinterpret_cast<std::uint64_t>(&m)));
}

/// Sends `m` on `endpoint` (needs Send) and waits for the reply.
inline SysError call(std::uint64_t endpoint, const Message& m, Message& reply) noexcept {
    return static_cast<SysError>(
        syscall(Number::Call, endpoint, reinterpret_cast<std::uint64_t>(&m), reinterpret_cast<std::uint64_t>(&reply)));
}

/// Answers the last caller received.
inline SysError reply(const Message& m) noexcept {
    return static_cast<SysError>(syscall(Number::Reply, reinterpret_cast<std::uint64_t>(&m)));
}

}  // namespace aios::user

#pragma once

// System calls for user programs (numbers and errors in aios/kernel/syscall.hpp). Freestanding:
// no libc, no heap, no writable globals.

#include <cstddef>
#include <cstdint>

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

}  // namespace aios::user

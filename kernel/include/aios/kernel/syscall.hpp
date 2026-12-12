#pragma once

// The system call interface: the only way a protection domain reaches the kernel. Every call that
// touches an object names it by a capability handle in the caller's own space.
//   rax = number, rdi, rsi, rdx, r10, r8 = arguments; rax = result (0 or a SysError).

#include <cstdint>

namespace aios::kernel::sys {

enum class Number : std::uint64_t {
    Exit = 0,        ///< (status) never returns
    DebugWrite = 1,  ///< (console cap, user pointer, length) needs Write on the console object
};

enum class SysError : std::uint64_t {
    Ok = 0,
    UnknownCall = 1,
    InvalidCapability = 2,
    InsufficientRights = 3,
    BadUserPointer = 4,
    TooLarge = 5,
};

inline constexpr std::uint64_t kMaxDebugWrite = 256;

}  // namespace aios::kernel::sys

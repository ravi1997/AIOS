#pragma once

// User-visible message layout for IPC calls is ipc::Message (128 bytes): tag at 0, sender at 8,
// length at 12, payload at 16.
//
// The system call interface: the only way a protection domain reaches the kernel. Every call that
// touches an object names it by a capability handle in the caller's own space.
//   rax = number, rdi, rsi, rdx, r10, r8 = arguments; rax = result (0 or a SysError).

#include <cstdint>

namespace aios::kernel::sys {

enum class Number : std::uint64_t {
    Exit = 0,          ///< (status) never returns
    DebugWrite = 1,    ///< (console cap, user pointer, length) needs Write on the console object
    Send = 2,          ///< (endpoint cap, message pointer) needs Send; blocks until received
    Recv = 3,          ///< (endpoint cap, message out pointer) needs Receive; blocks until a message
    Call = 4,          ///< (endpoint cap, message pointer, reply out pointer) needs Send; blocks for the reply
    Reply = 5,         ///< (message pointer) answers the last caller received; never blocks
    MapFrame = 6,      ///< (Frame or DeviceFrame cap, page-aligned user address) needs Read; Write makes it writable
    FrameAddress = 7,  ///< (Frame cap, out pointer to u64) needs Read; the physical address, for DMA
    Wait = 8,     ///< (endpoint cap, message out pointer) needs Receive; notifications only, even while a reply is owed
    Clock = 9,    ///< (ClockReading out pointer) no capability; NoClock until the kernel has calibrated the TSC
    PortIn = 10,  ///< (IoPort cap, out pointer to u64) needs Read; the byte read from the cap's port
    PortOut = 11,  ///< (IoPort cap, byte) needs Write; writes the byte to the cap's port
    Timeout = 12,  ///< (endpoint cap, bits, ms) needs Send and Receive; after at least ms the endpoint is notified
                   ///< with bits; one per thread, arming again replaces it, bits 0 cancels it
};

enum class SysError : std::uint64_t {
    Ok = 0,
    UnknownCall = 1,
    InvalidCapability = 2,
    InsufficientRights = 3,
    BadUserPointer = 4,
    TooLarge = 5,
    PeerDied = 6,       ///< the other side of a call exited first
    NoCaller = 7,       ///< reply with nobody waiting
    ReplyPending = 8,   ///< receive while a reply is still owed
    AlreadyMapped = 9,  ///< something is already mapped at that address
    OutOfMemory = 10,   ///< no frame for a page table
    NoClock = 11,       ///< the kernel has no clock (TSC calibration failed)
    BitsInUse = 12,     ///< timeout bits that a device interrupt already notifies the endpoint with
};

/// What the Clock call writes: nanoseconds since the kernel started its clock, which never
/// decrease, and the wall time in nanoseconds since 1970 (0 when the machine has no usable RTC).
struct ClockReading {
    std::uint64_t monotonic_ns;
    std::uint64_t unix_ns;
};

inline constexpr std::uint64_t kMaxDebugWrite = 256;

}  // namespace aios::kernel::sys

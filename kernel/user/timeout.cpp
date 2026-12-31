// Checks the Timeout system call (roadmap M14.9a) on an endpoint nobody else notifies: a timeout
// wakes a Wait no earlier than asked, arming again replaces the earlier timeout, bits 0 cancels it,
// and a capability without both Send and Receive (the console's, or Receive alone) is refused.
// Exits with 0 when all of that holds, else the failed check's number.

#include <cstdint>
#include <optional>

#include "aios/user/sys.hpp"

namespace {

namespace user = aios::user;

/// The bits of the next notification on `endpoint`, or nullopt if waiting failed.
std::optional<std::uint64_t> next_bits(std::uint64_t endpoint) noexcept {
    user::Message note;
    if (user::wait(endpoint, note) != user::SysError::Ok) {
        return std::nullopt;
    }
    return note.as<std::uint64_t>(aios::kernel::ipc::kNotificationTag);
}

}  // namespace

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t endpoint) noexcept {
    // The console's capability is no endpoint with Send and Receive; the next handle holds this
    // endpoint with Receive alone, which may wait there but not have the kernel notify it.
    if (user::timeout(console, 0x1, 1) != user::SysError::InsufficientRights ||
        user::timeout(endpoint + 1, 0x1, 1) != user::SysError::InsufficientRights) {
        return 1;
    }
    aios::kernel::sys::ClockReading before{};
    aios::kernel::sys::ClockReading after{};
    if (user::clock(before) != user::SysError::Ok || user::timeout(endpoint, 0x4, 5) != user::SysError::Ok ||
        next_bits(endpoint) != 0x4 || user::clock(after) != user::SysError::Ok) {
        return 2;
    }
    if (after.monotonic_ns - before.monotonic_ns < 5'000'000) {
        return 3;  // woke early
    }
    // Replacing: the 1-second timeout must never fire, only the 2 ms one that replaced it.
    if (user::timeout(endpoint, 0x1, 1000) != user::SysError::Ok ||
        user::timeout(endpoint, 0x8, 2) != user::SysError::Ok || next_bits(endpoint) != 0x8) {
        return 4;
    }
    // Cancelling: the 3 ms timeout is gone, so the wait ends on the later 20 ms one alone.
    if (user::timeout(endpoint, 0x2, 3) != user::SysError::Ok || user::timeout(endpoint, 0, 0) != user::SysError::Ok ||
        user::timeout(endpoint, 0x10, 20) != user::SysError::Ok || next_bits(endpoint) != 0x10) {
        return 5;
    }
    constexpr char kDone[] = "AIOS user: a timeout woke a wait no earlier than asked, and was replaced and cancelled\n";
    return user::print(console, kDone) == user::SysError::Ok ? 0 : 6;
}

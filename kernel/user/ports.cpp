// Uses I/O port capabilities (roadmap M14.1b2a). It holds, by handle: 0 console (Write), 1 the
// i8042 status port 0x64 (Read), 2 the POST diagnostic port 0x80 (Write). It reads port 0x64 and
// writes port 0x80, and checks that the kernel refuses everything else: writing the read-only
// port, reading the write-only one, a handle it does not hold, the console as a port to read, a
// bad pointer and a value wider than a byte. Exits with 0 when all of that holds, else the failed
// check's number.

#include <cstdint>

#include "aios/user/sys.hpp"

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t /*unused*/) noexcept {
    using aios::user::SysError;
    constexpr std::uint64_t kStatus = 1;
    constexpr std::uint64_t kPost = 2;
    constexpr std::uint64_t kMissing = 3;
    std::uint64_t value = ~std::uint64_t{0};
    if (aios::user::port_in(kStatus, value) != SysError::Ok || value > 0xFF) {
        return 1;
    }
    if (aios::user::port_out(kPost, 0x52) != SysError::Ok) {
        return 2;
    }
    if (aios::user::port_out(kStatus, 0) != SysError::InsufficientRights ||
        aios::user::port_in(kPost, value) != SysError::InsufficientRights ||
        aios::user::port_in(console, value) != SysError::InsufficientRights) {
        return 3;
    }
    if (aios::user::port_in(kMissing, value) != SysError::InvalidCapability) {
        return 4;
    }
    if (aios::user::syscall(aios::user::Number::PortIn, kStatus, 0) !=
        static_cast<std::uint64_t>(SysError::BadUserPointer)) {
        return 5;
    }
    if (aios::user::port_out(kPost, 0x100) != SysError::TooLarge) {
        return 6;
    }
    constexpr char kDone[] = "AIOS user: read port 0x64 and wrote port 0x80; the kernel refused the rest\n";
    return aios::user::print(console, kDone) == SysError::Ok ? 0 : 7;
}

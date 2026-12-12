// The first user program written in C++: prints through the console capability in rdi and exits.

#include <cstdint>

#include "aios/user/sys.hpp"

namespace {

std::uint64_t checksum(const char* s, std::uint64_t n) noexcept {
    std::uint64_t h = 1469598103934665603ULL;
    for (std::uint64_t i = 0; i < n; ++i) {
        h = (h ^ static_cast<std::uint8_t>(s[i])) * 1099511628211ULL;
    }
    return h;
}

}  // namespace

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t /*unused*/) noexcept {
    constexpr char kHello[] = "AIOS user: hello from C++ in domain 9\n";
    if (aios::user::print(console, kHello) != aios::user::SysError::Ok) {
        return 1;
    }
    // Exits with a value computed at run time, so the kernel can tell the code really ran.
    return checksum(kHello, sizeof kHello - 1) & 0xFFFF;
}

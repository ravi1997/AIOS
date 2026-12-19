// Exercises the user stack (roadmap M6.17). With depth 0 it fills 12 KiB of stack and exits with a
// checksum of it; with depth 1 it writes just below the bottom of its 16 KiB stack, into the guard
// page, which must kill it with a page fault. The overflow case has a writable frame capability
// and first attempts to map the guard, which must be refused.

#include <cstdint>

#include "aios/user/sys.hpp"

namespace {

constexpr std::uint64_t kStackBytes = 4 * 4096;

[[gnu::noinline]] std::uint64_t fill(std::uint64_t seed) noexcept {
    volatile std::uint8_t buffer[12 * 1024];
    for (std::uint64_t i = 0; i < sizeof buffer; ++i) {
        buffer[i] = static_cast<std::uint8_t>(seed + i * 31);
    }
    std::uint64_t sum = 0;
    for (std::uint64_t i = 0; i < sizeof buffer; ++i) {
        sum = sum * 131 + buffer[i];
    }
    return sum;
}

}  // namespace

extern "C" std::uint64_t aios_main(std::uint64_t console_or_frame, std::uint64_t past_the_end) noexcept {
    if (past_the_end != 0) {
        std::uint64_t rsp = 0;
        asm volatile("movq %%rsp, %0" : "=r"(rsp));
        // rsp is within the top page; the byte below the stack's bottom is in the guard page.
        const std::uint64_t bottom = (rsp & ~std::uint64_t{4095}) + 4096 - kStackBytes;
        // Prove the capability works at an ordinary address, then check the guard is reserved.
        if (aios::user::map_frame(console_or_frame, 0x10000000) != aios::user::SysError::Ok ||
            aios::user::map_frame(console_or_frame, bottom - 4096) != aios::user::SysError::BadUserPointer) {
            return 2;
        }
        *reinterpret_cast<volatile std::uint8_t*>(bottom - 1) = 1;
        return 1;  // never reached
    }
    const std::uint64_t sum = fill(7);
    constexpr char kDone[] = "AIOS user: 12 KiB of stack used\n";
    if (aios::user::print(console_or_frame, kDone) != aios::user::SysError::Ok) {
        return 1;
    }
    return 100 + (sum & 0xFF);
}

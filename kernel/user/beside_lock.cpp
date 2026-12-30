// Two domains on two CPUs for roadmap M6.16j2c2: role 0 makes IPC calls that never block (Reply with
// no caller owed one, which the engine refuses with NoCaller), role 1 makes system calls that still
// take the big kernel lock (an empty DebugWrite on the console capability in rdi). The kernel counts
// the IPC operations that ran while another CPU held or waited for the big kernel lock.
// Exits 0, or 1 when a call returned something unexpected.

#include <cstdint>

#include "aios/user/sys.hpp"

namespace user = aios::user;

constexpr std::uint64_t kCalls = 20000;

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t role) noexcept {
    const user::Message m{};
    for (std::uint64_t i = 0; i < kCalls; ++i) {
        const user::SysError e = role == 0 ? user::reply(m) : user::debug_write(console, "", 0);
        if (e != (role == 0 ? user::SysError::NoCaller : user::SysError::Ok)) {
            return 1;
        }
    }
    return 0;
}

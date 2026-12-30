// IPC ping-pong between two domains (roadmap M6.16i), run with the two ends on different CPUs.
// rdi is the endpoint capability; rsi is the role: 0 serves (Receive), 1 calls (Send); roles 2 and 3
// are the same for 5000 rounds instead of 200 (roadmap M6.16j2c3b's hold probe). Each call
// carries a tag the server answers with tag + 1. Exits 0, or 100 + the round that went wrong.

#include <cstdint>

#include "aios/user/sys.hpp"

namespace user = aios::user;

constexpr std::uint64_t kRounds = 200;
constexpr std::uint64_t kLongRounds = 5000;

extern "C" std::uint64_t aios_main(std::uint64_t endpoint, std::uint64_t role) noexcept {
    user::Message m;
    user::Message answer;
    const std::uint64_t rounds = role >= 2 ? kLongRounds : kRounds;
    for (std::uint64_t i = 0; i < rounds; ++i) {
        if ((role & 1U) == 0) {
            if (user::recv(endpoint, m) != user::SysError::Ok) {
                return 100 + i;
            }
            m.tag += 1;
            if (user::reply(m) != user::SysError::Ok) {
                return 100 + i;
            }
        } else {
            m.tag = 2 * i;
            if (user::call(endpoint, m, answer) != user::SysError::Ok || answer.tag != 2 * i + 1) {
                return 100 + i;
            }
        }
    }
    return 0;
}

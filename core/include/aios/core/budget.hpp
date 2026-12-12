#pragma once

#include <cstdint>

namespace aios::core {

/// Resources a Step or Judgment may consume. The kernel enforces; a broker hands them out.
struct Budget {
    std::uint64_t cpu_ns{0};
    std::uint64_t memory_bytes{0};
    std::uint64_t tokens{0};

    [[nodiscard]] constexpr bool covers(const Budget& need) const noexcept {
        return cpu_ns >= need.cpu_ns && memory_bytes >= need.memory_bytes && tokens >= need.tokens;
    }

    constexpr bool operator==(const Budget&) const = default;
};

/// Saturating sum: a budget never wraps around to look small.
constexpr Budget operator+(const Budget& a, const Budget& b) noexcept {
    auto add = [](std::uint64_t x, std::uint64_t y) { return x > UINT64_MAX - y ? UINT64_MAX : x + y; };
    return Budget{add(a.cpu_ns, b.cpu_ns), add(a.memory_bytes, b.memory_bytes), add(a.tokens, b.tokens)};
}

}  // namespace aios::core

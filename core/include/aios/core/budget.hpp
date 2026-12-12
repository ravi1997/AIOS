#pragma once

#include <cstdint>
#include <optional>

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

/// Exact sum, or nullopt if any component overflows.
constexpr std::optional<Budget> checked_add(const Budget& a, const Budget& b) noexcept {
    if (a.cpu_ns > UINT64_MAX - b.cpu_ns || a.memory_bytes > UINT64_MAX - b.memory_bytes ||
        a.tokens > UINT64_MAX - b.tokens) {
        return std::nullopt;
    }
    return Budget{a.cpu_ns + b.cpu_ns, a.memory_bytes + b.memory_bytes, a.tokens + b.tokens};
}

/// Saturating sum: a budget never wraps around to look small.
constexpr Budget operator+(const Budget& a, const Budget& b) noexcept {
    auto add = [](std::uint64_t x, std::uint64_t y) { return x > UINT64_MAX - y ? UINT64_MAX : x + y; };
    return Budget{add(a.cpu_ns, b.cpu_ns), add(a.memory_bytes, b.memory_bytes), add(a.tokens, b.tokens)};
}

}  // namespace aios::core

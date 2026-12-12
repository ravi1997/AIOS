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

}  // namespace aios::core

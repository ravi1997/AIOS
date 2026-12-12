#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace aios::core {

/// Text of at most N bytes stored inline, so the Governor can explain a decision without
/// touching the heap. Appending past the capacity truncates and sets `truncated()`; it never
/// fails, because a shortened explanation must not turn a denial into an error.
template <std::size_t N>
class FixedText {
public:
    constexpr FixedText() = default;
    // Implicit, so a literal reads naturally where a FixedText is expected.
    constexpr FixedText(const char* s) noexcept { append(std::string_view{s}); }  // NOLINT(google-explicit-constructor)
    constexpr explicit FixedText(std::string_view s) noexcept { append(s); }
    constexpr explicit FixedText(std::uint64_t v) noexcept { append(v); }

    constexpr FixedText& append(std::string_view s) noexcept {
        for (const char c : s) {
            if (size_ == N) {
                truncated_ = true;
                break;
            }
            buf_[size_++] = c;
        }
        return *this;
    }

    /// Appends `v` in decimal.
    constexpr FixedText& append(std::uint64_t v) noexcept {
        std::array<char, 20> digits{};  // 2^64 has 20 decimal digits
        std::size_t n = 0;
        do {
            digits[n++] = static_cast<char>('0' + (v % 10));
            v /= 10;
        } while (v != 0);
        while (n > 0) {
            append(std::string_view{&digits[--n], 1});
        }
        return *this;
    }

    [[nodiscard]] constexpr std::string_view view() const noexcept { return {buf_.data(), size_}; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
    [[nodiscard]] constexpr bool truncated() const noexcept { return truncated_; }
    [[nodiscard]] std::string str() const { return std::string{view()}; }

    constexpr bool operator==(std::string_view other) const noexcept { return view() == other; }

private:
    std::array<char, N> buf_{};
    std::size_t size_{0};
    bool truncated_{false};
};

/// Joins a FixedText onto display text, e.g. `"refused: " + denial.detail`. This allocates; use
/// it only outside the Governor's decision path.
template <std::size_t N>
[[nodiscard]] std::string operator+(std::string_view lhs, const FixedText<N>& rhs) {
    std::string out;
    out.reserve(lhs.size() + rhs.size());
    out.append(lhs).append(rhs.view());
    return out;
}

}  // namespace aios::core

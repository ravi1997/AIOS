#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace aios::core {

/// A 256-bit digest.
using Digest = std::array<std::uint8_t, 32>;

/// SHA-256 (FIPS 180-4), written in-house so the audit chain needs no external library and
/// runs unchanged in the freestanding kernel.
class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept;
    void update(std::span<const std::uint8_t> bytes) noexcept;
    void update(std::string_view text) noexcept;
    /// Finishes the hash and resets the state for reuse.
    [[nodiscard]] Digest finish() noexcept;

    [[nodiscard]] static Digest hash(std::string_view text) noexcept {
        Sha256 h;
        h.update(text);
        return h.finish();
    }

private:
    void compress(const std::uint8_t* block) noexcept;

    std::array<std::uint32_t, 8> state_{};
    std::array<std::uint8_t, 64> buffer_{};
    std::size_t buffered_{0};
    std::uint64_t total_bytes_{0};
};

/// Lower-case hex of a digest.
[[nodiscard]] std::string to_hex(const Digest& d);

}  // namespace aios::core

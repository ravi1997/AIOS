#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace aios::core {

/// A 512-bit digest.
using Digest512 = std::array<std::uint8_t, 64>;

/// SHA-512 (FIPS 180-4), written in-house for Ed25519 signatures on user approvals and Policy
/// changes (M1.7), so verifying them needs no external library and runs in the freestanding kernel.
class Sha512 {
public:
    Sha512() noexcept { reset(); }

    void reset() noexcept;
    void update(std::span<const std::uint8_t> bytes) noexcept;
    void update(std::string_view text) noexcept;
    /// Finishes the hash and resets the state for reuse.
    [[nodiscard]] Digest512 finish() noexcept;

    [[nodiscard]] static Digest512 hash(std::string_view text) noexcept {
        Sha512 h;
        h.update(text);
        return h.finish();
    }

private:
    void compress(const std::uint8_t* block) noexcept;

    std::array<std::uint64_t, 8> state_{};
    std::array<std::uint8_t, 128> buffer_{};
    std::size_t buffered_{0};
    std::uint64_t total_bytes_{0};  ///< Messages stay below 2^61 bytes, so the high length word is 0.
};

/// Lower-case hex of a 512-bit digest.
[[nodiscard]] std::string to_hex(const Digest512& d);

}  // namespace aios::core

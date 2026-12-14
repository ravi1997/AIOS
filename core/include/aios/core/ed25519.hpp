#pragma once

#include <array>
#include <cstdint>
#include <span>

/// Ed25519 signatures (RFC 8032), written in-house so signed user approvals and Policy changes
/// (M1.7c, M1.7d) need no external library and verify in the freestanding kernel. Signing and key
/// derivation run in constant time (no branch or index depends on a secret); nothing allocates.
/// The Governor will hold only `PublicKey`s, so it can check an approval but never make one.
namespace aios::core::ed25519 {

/// The 32-byte secret seed a key pair is derived from. Distinct types keep a seed from being
/// passed where a public key is expected.
struct Seed {
    std::array<std::uint8_t, 32> bytes{};
};

struct PublicKey {
    std::array<std::uint8_t, 32> bytes{};
    friend bool operator==(const PublicKey&, const PublicKey&) = default;
};

struct Signature {
    std::array<std::uint8_t, 64> bytes{};
    friend bool operator==(const Signature&, const Signature&) = default;
};

[[nodiscard]] PublicKey public_key(const Seed& seed) noexcept;
[[nodiscard]] Signature sign(const Seed& seed, std::span<const std::uint8_t> message) noexcept;
/// True only for a valid signature by `key` over `message`. Refuses a non-canonical key and a
/// signature whose S is not below the group order, so every message has one valid signature.
[[nodiscard]] bool verify(const PublicKey& key, std::span<const std::uint8_t> message,
                          const Signature& signature) noexcept;

}  // namespace aios::core::ed25519

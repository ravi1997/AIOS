// Ed25519 (RFC 8032) against the RFC's test vectors (M1.7b). Signed UserApprovals (M1.7c) and
// Policy changes (M1.7d) are verified with it.

#include "aios/core/ed25519.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

namespace ed = aios::core::ed25519;

namespace {

std::vector<std::uint8_t> from_hex(std::string_view hex) {
    auto nibble = [](char c) -> std::uint8_t { return static_cast<std::uint8_t>(c <= '9' ? c - '0' : c - 'a' + 10); };
    std::vector<std::uint8_t> out;
    for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
        out.push_back(static_cast<std::uint8_t>((nibble(hex[i]) << 4U) | nibble(hex[i + 1])));
    }
    return out;
}

template <std::size_t N>
std::array<std::uint8_t, N> fixed(std::string_view hex) {
    std::array<std::uint8_t, N> out{};
    const auto bytes = from_hex(hex);
    REQUIRE(bytes.size() == N);
    for (std::size_t i = 0; i < N; ++i) {
        out[i] = bytes[i];
    }
    return out;
}

struct Vector {
    std::string_view seed;
    std::string_view public_key;
    std::string_view message;
    std::string_view signature;
};

// RFC 8032 section 7.1, TEST 1 to TEST 3 and TEST SHA(abc).
constexpr std::array kVectors{
    Vector{"9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
           "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
           "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
           "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"},
    Vector{"4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
           "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
           "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
           "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"},
    Vector{"c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
           "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
           "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
           "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"},
    Vector{"833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42",
           "ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf",
           "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
           "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
           "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b589"
           "09351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17ad9bef1177331a704"},
};

}  // namespace

TEST_CASE("ed25519 derives the RFC 8032 public keys") {
    for (const auto& v : kVectors) {
        CHECK(ed::public_key(ed::Seed{fixed<32>(v.seed)}).bytes == fixed<32>(v.public_key));
    }
}

TEST_CASE("ed25519 signs the RFC 8032 messages") {
    for (const auto& v : kVectors) {
        const auto message = from_hex(v.message);
        CHECK(ed::sign(ed::Seed{fixed<32>(v.seed)}, message).bytes == fixed<64>(v.signature));
    }
}

TEST_CASE("ed25519 verifies the RFC 8032 signatures") {
    for (const auto& v : kVectors) {
        const auto message = from_hex(v.message);
        CHECK(ed::verify(ed::PublicKey{fixed<32>(v.public_key)}, message, ed::Signature{fixed<64>(v.signature)}));
    }
}

TEST_CASE("ed25519 rejects a changed message, signature or key") {
    const auto& v = kVectors[2];
    const ed::PublicKey key{fixed<32>(v.public_key)};
    const ed::Signature good{fixed<64>(v.signature)};
    auto message = from_hex(v.message);
    REQUIRE(ed::verify(key, message, good));

    message[0] ^= 0x01U;
    CHECK_FALSE(ed::verify(key, message, good));
    message[0] ^= 0x01U;

    for (const std::size_t at : {std::size_t{0}, std::size_t{31}, std::size_t{32}, std::size_t{63}}) {
        ed::Signature bad = good;
        bad.bytes[at] ^= 0x01U;
        CHECK_FALSE(ed::verify(key, message, bad));
    }
    CHECK_FALSE(ed::verify(ed::PublicKey{fixed<32>(kVectors[0].public_key)}, message, good));
}

TEST_CASE("ed25519 rejects a malleable signature whose S is not below the group order") {
    // S + L verifies the same equation, so RFC 8032 requires S < L to keep signatures unique.
    const auto& v = kVectors[0];
    ed::Signature sig{fixed<64>(v.signature)};
    constexpr std::array<std::uint8_t, 32> kOrder{0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7,
                                                  0xa2, 0xde, 0xf9, 0xde, 0x14, 0,    0,    0,    0,    0,    0,
                                                  0,    0,    0,    0,    0,    0,    0,    0,    0,    0x10};
    unsigned carry = 0;
    for (std::size_t i = 0; i < 32; ++i) {
        carry += unsigned{sig.bytes[32 + i]} + kOrder[i];
        sig.bytes[32 + i] = static_cast<std::uint8_t>(carry);
        carry >>= 8U;
    }
    REQUIRE(carry == 0);
    CHECK_FALSE(ed::verify(ed::PublicKey{fixed<32>(v.public_key)}, std::span<const std::uint8_t>{}, sig));
}

TEST_CASE("ed25519 rejects a public key that is not a canonical curve point") {
    const auto& v = kVectors[0];
    const ed::Signature sig{fixed<64>(v.signature)};
    // y = p (not reduced) and y = 2, which has no x on the curve.
    ed::PublicKey unreduced{fixed<32>("edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f")};
    ed::PublicKey off_curve{fixed<32>("0200000000000000000000000000000000000000000000000000000000000000")};
    CHECK_FALSE(ed::verify(unreduced, std::span<const std::uint8_t>{}, sig));
    CHECK_FALSE(ed::verify(off_curve, std::span<const std::uint8_t>{}, sig));
}

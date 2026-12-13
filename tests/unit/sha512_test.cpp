// SHA-512 against FIPS 180-4 / NIST CAVP test vectors (M1.7a). Ed25519 (M1.7b) hashes with it.

#include "aios/core/sha512.hpp"

#include <cstddef>
#include <string>
#include <string_view>

#include <doctest/doctest.h>

using aios::core::Sha512;
using aios::core::to_hex;

TEST_CASE("sha512 of the empty string") {
    CHECK(to_hex(Sha512::hash("")) ==
          "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce"
          "47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e");
}

TEST_CASE("sha512 of 'abc' (FIPS 180-4 example)") {
    CHECK(to_hex(Sha512::hash("abc")) ==
          "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
          "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f");
}

TEST_CASE("sha512 of the 448-bit message") {
    CHECK(to_hex(Sha512::hash("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
          "204a8fc6dda82f0a0ced7beb8e08a41657c16ef468b228a8279be331a703c335"
          "96fd15c13b1b07f9aa1d3bea57789ca031ad85c7a71dd70354ec631238ca3445");
}

TEST_CASE("sha512 of the 896-bit two-block message") {
    CHECK(to_hex(Sha512::hash("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
                              "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu")) ==
          "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018"
          "501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909");
}

TEST_CASE("sha512 of one million 'a'") {
    CHECK(to_hex(Sha512::hash(std::string(1'000'000, 'a'))) ==
          "e718483d0ce769644e2e42c7bc15b4638e1f98b13b2044285632a803afa973eb"
          "de0ff244877ea60a4cb0432ce577c31beb009c5c2c49aa2e4eadb217ad8cc09b");
}

TEST_CASE("sha512 incremental updates equal one-shot hashing at every split point") {
    // 240 bytes crosses the 112-byte padding boundary and the 128-byte block boundary.
    std::string msg;
    for (std::size_t i = 0; i < 240; ++i) {
        msg.push_back(static_cast<char>('a' + (i % 26)));
    }
    const auto expected = Sha512::hash(msg);
    for (std::size_t split = 0; split <= msg.size(); ++split) {
        Sha512 h;
        h.update(std::string_view(msg).substr(0, split));
        h.update(std::string_view(msg).substr(split));
        CHECK(h.finish() == expected);
    }
}

TEST_CASE("sha512 padding is right at every length around the block boundary") {
    // Each length hashes differently, and finish() resets the state for reuse.
    Sha512 h;
    for (std::size_t len = 100; len <= 140; ++len) {
        const std::string msg(len, 'x');
        h.update(msg);
        const auto d = h.finish();
        CHECK(d == Sha512::hash(msg));
        CHECK(d != Sha512::hash(std::string(len + 1, 'x')));
    }
}

// Ed25519 (RFC 8032), after the structure of TweetNaCl (public domain): field elements are 16
// signed 16-bit limbs, points use extended coordinates, scalars are reduced byte-wise mod L.
// Every operation on secret data runs the same instructions whatever the data: the ladder swaps
// with masks, never branches. Verification works on public data only.

#include "aios/core/ed25519.hpp"

#include <cstddef>

#include "aios/core/sha512.hpp"

namespace aios::core::ed25519 {
namespace {

/// An element of GF(2^255 - 19): limb i holds bits 16i..16i+15, loosely reduced.
using Fe = std::array<std::int64_t, 16>;
/// A point in extended coordinates (X, Y, Z, T) with x = X/Z, y = Y/Z, xy = T/Z.
using Point = std::array<Fe, 4>;
using Bytes32 = std::array<std::uint8_t, 32>;

constexpr Fe kZero{};
constexpr Fe kOne{1};
// d = -121665/121666, 2d, sqrt(-1), and the base point's coordinates.
constexpr Fe kD{0x78a3, 0x1359, 0x4dca, 0x75eb, 0xd8ab, 0x4141, 0x0a4d, 0x0070,
                0xe898, 0x7779, 0x4079, 0x8cc7, 0xfe73, 0x2b6f, 0x6cee, 0x5203};
constexpr Fe kD2{0xf159, 0x26b2, 0x9b94, 0xebd6, 0xb156, 0x8283, 0x149a, 0x00e0,
                 0xd130, 0xeef3, 0x80f2, 0x198e, 0xfce7, 0x56df, 0xd9dc, 0x2406};
constexpr Fe kSqrtM1{0xa0b0, 0x4a0e, 0x1b27, 0xc4ee, 0xe478, 0xad2f, 0x1806, 0x2f43,
                     0xd7a7, 0x3dfb, 0x0099, 0x2b4d, 0xdf0b, 0x4fc1, 0x2480, 0x2b83};
constexpr Fe kBaseX{0xd51a, 0x8f25, 0x2d60, 0xc956, 0xa7b2, 0x9525, 0xc760, 0x692c,
                    0xdc5c, 0xfdd6, 0xe231, 0xc0a4, 0x53fe, 0xcd6e, 0x36d3, 0x2169};
constexpr Fe kBaseY{0x6658, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666,
                    0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666};
/// The group order L = 2^252 + 27742317777372353535851937790883648493, little-endian.
constexpr std::array<std::int64_t, 32> kOrder{0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7,
                                              0xa2, 0xde, 0xf9, 0xde, 0x14, 0,    0,    0,    0,    0,    0,
                                              0,    0,    0,    0,    0,    0,    0,    0,    0,    0x10};

void carry(Fe& o) noexcept {
    for (std::size_t i = 0; i < 16; ++i) {
        o[i] += std::int64_t{1} << 16U;
        const std::int64_t c = o[i] >> 16;  // arithmetic shift (C++20)
        if (i < 15) {
            o[i + 1] += c - 1;
        } else {
            o[0] += 38 * (c - 1);  // 2^256 = 38 mod p
        }
        o[i] -= c * 65536;
    }
}

/// Swaps p and q when bit is 1, with the same instructions either way.
void swap_if(Fe& p, Fe& q, std::int64_t bit) noexcept {
    const std::int64_t mask = ~(bit - 1);
    for (std::size_t i = 0; i < 16; ++i) {
        const std::int64_t t = mask & (p[i] ^ q[i]);
        p[i] ^= t;
        q[i] ^= t;
    }
}

Fe add(const Fe& a, const Fe& b) noexcept {
    Fe o{};
    for (std::size_t i = 0; i < 16; ++i) {
        o[i] = a[i] + b[i];
    }
    return o;
}

Fe sub(const Fe& a, const Fe& b) noexcept {
    Fe o{};
    for (std::size_t i = 0; i < 16; ++i) {
        o[i] = a[i] - b[i];
    }
    return o;
}

Fe mul(const Fe& a, const Fe& b) noexcept {
    std::array<std::int64_t, 31> t{};
    for (std::size_t i = 0; i < 16; ++i) {
        for (std::size_t j = 0; j < 16; ++j) {
            t[i + j] += a[i] * b[j];
        }
    }
    for (std::size_t i = 0; i < 15; ++i) {
        t[i] += 38 * t[i + 16];
    }
    Fe o{};
    for (std::size_t i = 0; i < 16; ++i) {
        o[i] = t[i];
    }
    carry(o);
    carry(o);
    return o;
}

Fe square(const Fe& a) noexcept {
    return mul(a, a);
}

/// a^(p-2) = 1/a.
Fe invert(const Fe& a) noexcept {
    Fe c = a;
    for (int i = 253; i >= 0; --i) {
        c = square(c);
        if (i != 2 && i != 4) {
            c = mul(c, a);
        }
    }
    return c;
}

/// a^((p-5)/8), the core of the square root.
Fe pow2523(const Fe& a) noexcept {
    Fe c = a;
    for (int i = 250; i >= 0; --i) {
        c = square(c);
        if (i != 1) {
            c = mul(c, a);
        }
    }
    return c;
}

/// The canonical (fully reduced) little-endian encoding.
Bytes32 pack(const Fe& n) noexcept {
    Fe t = n;
    carry(t);
    carry(t);
    carry(t);
    for (int pass = 0; pass < 2; ++pass) {
        Fe m{};
        m[0] = t[0] - 0xffed;
        for (std::size_t i = 1; i < 15; ++i) {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        const std::int64_t borrow = (m[15] >> 16) & 1;
        m[14] &= 0xffff;
        swap_if(t, m, 1 - borrow);  // keep t - p unless it went negative
    }
    Bytes32 o{};
    for (std::size_t i = 0; i < 16; ++i) {
        o[2 * i] = static_cast<std::uint8_t>(t[i] & 0xff);
        o[(2 * i) + 1] = static_cast<std::uint8_t>(t[i] >> 8);
    }
    return o;
}

Fe unpack(const Bytes32& n) noexcept {
    Fe o{};
    for (std::size_t i = 0; i < 16; ++i) {
        o[i] = std::int64_t{n[2 * i]} + (std::int64_t{n[(2 * i) + 1]} << 8U);
    }
    o[15] &= 0x7fff;
    return o;
}

/// Constant-time equality of encodings.
bool same(const Bytes32& a, const Bytes32& b) noexcept {
    unsigned diff = 0;
    for (std::size_t i = 0; i < 32; ++i) {
        diff |= unsigned{a[i]} ^ unsigned { b[i] };
    }
    return diff == 0;
}

bool equal(const Fe& a, const Fe& b) noexcept {
    return same(pack(a), pack(b));
}
std::uint8_t parity(const Fe& a) noexcept {
    return pack(a)[0] & 1U;
}

/// p += q (the unified addition law, so it also doubles).
void add_point(Point& p, const Point& q) noexcept {
    const Fe a = mul(sub(p[1], p[0]), sub(q[1], q[0]));
    const Fe b = mul(add(p[0], p[1]), add(q[0], q[1]));
    const Fe c = mul(mul(p[3], q[3]), kD2);
    Fe d = mul(p[2], q[2]);
    d = add(d, d);
    const Fe e = sub(b, a);
    const Fe f = sub(d, c);
    const Fe g = add(d, c);
    const Fe h = add(b, a);
    p = Point{mul(e, f), mul(h, g), mul(g, f), mul(e, h)};
}

void swap_if(Point& p, Point& q, std::int64_t bit) noexcept {
    for (std::size_t i = 0; i < 4; ++i) {
        swap_if(p[i], q[i], bit);
    }
}

Bytes32 pack(const Point& p) noexcept {
    const Fe zi = invert(p[2]);
    Bytes32 r = pack(mul(p[1], zi));
    r[31] ^= static_cast<std::uint8_t>(parity(mul(p[0], zi)) << 7U);
    return r;
}

/// s * q over all 256 bits of s, swapping by mask: no branch depends on s.
Point scalar_mult(Point q, const Bytes32& s) noexcept {
    Point p{kZero, kOne, kOne, kZero};
    for (int i = 255; i >= 0; --i) {
        const auto bit = static_cast<std::int64_t>((s[static_cast<std::size_t>(i) / 8] >> (i & 7)) & 1U);
        swap_if(p, q, bit);
        add_point(q, p);
        add_point(p, p);
        swap_if(p, q, bit);
    }
    return p;
}

Point scalar_base(const Bytes32& s) noexcept {
    return scalar_mult(Point{kBaseX, kBaseY, kOne, mul(kBaseX, kBaseY)}, s);
}

/// x mod L, for a little-endian x of up to 64 byte-sized (possibly larger) limbs.
Bytes32 mod_order(std::array<std::int64_t, 64>& x) noexcept {
    for (std::size_t i = 63; i >= 32; --i) {
        std::int64_t c = 0;
        std::size_t j = i - 32;
        for (; j < i - 12; ++j) {
            x[j] += c - (16 * x[i] * kOrder[j - (i - 32)]);
            c = (x[j] + 128) >> 8;
            x[j] -= c * 256;
        }
        x[j] += c;
        x[i] = 0;
    }
    std::int64_t c = 0;
    for (std::size_t j = 0; j < 32; ++j) {
        x[j] += c - ((x[31] >> 4) * kOrder[j]);
        c = x[j] >> 8;
        x[j] &= 255;
    }
    for (std::size_t j = 0; j < 32; ++j) {
        x[j] -= c * kOrder[j];
    }
    Bytes32 r{};
    for (std::size_t i = 0; i < 32; ++i) {
        x[i + 1] += x[i] >> 8;
        r[i] = static_cast<std::uint8_t>(x[i] & 255);
    }
    return r;
}

Bytes32 reduce(const Digest512& h) noexcept {
    std::array<std::int64_t, 64> x{};
    for (std::size_t i = 0; i < 64; ++i) {
        x[i] = h[i];
    }
    return mod_order(x);
}

/// The clamped secret scalar (first half) and the nonce prefix (second half).
Digest512 expand(const Seed& seed) noexcept {
    Sha512 h;
    h.update(seed.bytes);
    Digest512 d = h.finish();
    d[0] &= 248U;
    d[31] &= 127U;
    d[31] |= 64U;
    return d;
}

Bytes32 first_half(const Digest512& d) noexcept {
    Bytes32 r{};
    for (std::size_t i = 0; i < 32; ++i) {
        r[i] = d[i];
    }
    return r;
}

/// SHA-512(R || A || M) reduced mod L.
Bytes32 challenge(std::span<const std::uint8_t> r, const PublicKey& key,
                  std::span<const std::uint8_t> message) noexcept {
    Sha512 h;
    h.update(r);
    h.update(key.bytes);
    h.update(message);
    return reduce(h.finish());
}

/// Decodes a public key as the point -A. Fails for a y that is not reduced, a y with no x on the
/// curve, and the encoding of x = 0 with the sign bit set (RFC 8032 section 5.1.3).
bool decode_negated(const Bytes32& encoded, Point& out) noexcept {
    const Fe y = unpack(encoded);
    Bytes32 canonical = encoded;
    canonical[31] &= 0x7fU;
    if (!same(pack(y), canonical)) {
        return false;
    }
    const Fe num = sub(square(y), kOne);           // y^2 - 1
    const Fe den = add(mul(square(y), kD), kOne);  // d y^2 + 1
    const Fe den2 = square(den);
    const Fe den6 = mul(square(den2), den2);
    Fe x = mul(mul(pow2523(mul(mul(den6, num), den)), num), mul(den, den));
    x = mul(x, den);
    if (!equal(mul(square(x), den), num)) {
        x = mul(x, kSqrtM1);
    }
    if (!equal(mul(square(x), den), num)) {
        return false;
    }
    const std::uint8_t sign = encoded[31] >> 7U;
    if (sign == 1 && equal(x, kZero)) {
        return false;
    }
    if (parity(x) == sign) {
        x = sub(kZero, x);  // negate, so the result is -A
    }
    out = Point{x, y, kOne, mul(x, y)};
    return true;
}

/// True when the little-endian scalar s is below L.
bool below_order(std::span<const std::uint8_t, 32> s) noexcept {
    for (std::size_t i = 32; i-- > 0;) {
        if (s[i] != kOrder[i]) {
            return s[i] < kOrder[i];
        }
    }
    return false;
}

}  // namespace

PublicKey public_key(const Seed& seed) noexcept {
    return PublicKey{pack(scalar_base(first_half(expand(seed))))};
}

Signature sign(const Seed& seed, std::span<const std::uint8_t> message) noexcept {
    const Digest512 d = expand(seed);
    const PublicKey key{pack(scalar_base(first_half(d)))};

    Sha512 nonce_hash;
    nonce_hash.update(std::span(d).subspan<32>());
    nonce_hash.update(message);
    const Bytes32 r = reduce(nonce_hash.finish());
    const Bytes32 big_r = pack(scalar_base(r));
    const Bytes32 k = challenge(big_r, key, message);

    // S = r + k * a mod L.
    std::array<std::int64_t, 64> x{};
    for (std::size_t i = 0; i < 32; ++i) {
        x[i] = r[i];
    }
    for (std::size_t i = 0; i < 32; ++i) {
        for (std::size_t j = 0; j < 32; ++j) {
            x[i + j] += std::int64_t{k[i]} * std::int64_t{d[j]};
        }
    }
    const Bytes32 s = mod_order(x);

    Signature sig;
    for (std::size_t i = 0; i < 32; ++i) {
        sig.bytes[i] = big_r[i];
        sig.bytes[32 + i] = s[i];
    }
    return sig;
}

bool verify(const PublicKey& key, std::span<const std::uint8_t> message, const Signature& signature) noexcept {
    const std::span<const std::uint8_t, 64> sig{signature.bytes};
    if (!below_order(sig.subspan<32, 32>())) {
        return false;
    }
    Point minus_a{};
    if (!decode_negated(key.bytes, minus_a)) {
        return false;
    }
    const Bytes32 k = challenge(sig.first<32>(), key, message);
    Bytes32 s{};
    for (std::size_t i = 0; i < 32; ++i) {
        s[i] = sig[32 + i];
    }
    // R' = S B - k A must encode to R.
    Point p = scalar_mult(minus_a, k);
    add_point(p, scalar_base(s));
    Bytes32 r{};
    for (std::size_t i = 0; i < 32; ++i) {
        r[i] = sig[i];
    }
    return same(pack(p), r);
}

}  // namespace aios::core::ed25519

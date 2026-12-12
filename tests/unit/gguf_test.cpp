#include "aios/nn/gguf.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

using namespace aios::nn;

namespace {

// Builds GGUF v3 bytes field by field, little-endian, for tests.
struct Writer {
    std::vector<std::uint8_t> out;
    template <class T>
    Writer& num(T v) {
        std::array<std::uint8_t, sizeof(T)> b{};
        std::memcpy(b.data(), &v, sizeof(T));
        out.insert(out.end(), b.begin(), b.end());
        return *this;
    }
    Writer& str(std::string_view s) {
        num<std::uint64_t>(s.size());
        out.insert(out.end(), s.begin(), s.end());
        return *this;
    }
    Writer& pad_to(std::size_t align) {
        while (out.size() % align != 0) {
            out.push_back(0);
        }
        return *this;
    }
};

constexpr std::uint32_t kMagic = 0x46554747U;  // "GGUF"

// A file with two metadata entries and one 2x3 F32 tensor holding 0..5.
std::vector<std::uint8_t> sample() {
    Writer w;
    w.num(kMagic).num<std::uint32_t>(3).num<std::uint64_t>(1).num<std::uint64_t>(3);
    w.str("general.architecture").num<std::uint32_t>(8).str("tiny");
    w.str("tiny.context_length").num<std::uint32_t>(4).num<std::uint32_t>(64);
    w.str("tiny.scales").num<std::uint32_t>(9).num<std::uint32_t>(6).num<std::uint64_t>(2).num(0.5F).num(2.0F);
    w.str("w")
        .num<std::uint32_t>(2)
        .num<std::uint64_t>(3)
        .num<std::uint64_t>(2)
        .num<std::uint32_t>(0)
        .num<std::uint64_t>(0);
    w.pad_to(32);
    for (int i = 0; i < 6; ++i) {
        w.num(static_cast<float>(i));
    }
    return w.out;
}

}  // namespace

TEST_CASE("a GGUF v3 header, metadata and tensor table parse") {
    const auto bytes = sample();
    auto f = parse_gguf(bytes);
    REQUIRE(f.has_value());
    CHECK(f->version == 3);
    CHECK(f->data_offset % 32 == 0);
    REQUIRE(f->find("general.architecture") != nullptr);
    CHECK(std::get<std::string>(*f->find("general.architecture")) == "tiny");
    CHECK(std::get<std::uint64_t>(*f->find("tiny.context_length")) == 64);
    const auto& scales = std::get<GgufArray>(*f->find("tiny.scales"));
    REQUIRE(scales.size() == 2);
    CHECK(std::get<double>(scales[1]) == 2.0);
    CHECK(f->find("missing") == nullptr);

    REQUIRE(f->tensors.size() == 1);
    const auto& t = f->tensors.front();
    CHECK(t.name == "w");
    CHECK(t.dims == std::vector<std::uint64_t>{3, 2});  // GGUF lists the fastest-varying dim first
    CHECK(t.type == GgmlType::F32);
}

TEST_CASE("an F32 tensor reads back as a row-major Tensor") {
    const auto bytes = sample();
    auto f = parse_gguf(bytes);
    REQUIRE(f.has_value());
    auto w = read_f32_tensor(*f, bytes, "w");
    REQUIRE(w.has_value());
    REQUIRE(w->shape().rank() == 2);
    CHECK(w->shape()[0] == 2);
    CHECK(w->shape()[1] == 3);
    CHECK(w->at(1, 2) == 5.0F);
    CHECK(read_f32_tensor(*f, bytes, "nope").error() == GgufError::NoSuchTensor);
}

TEST_CASE("malformed GGUF is refused, never read past the end") {
    auto bytes = sample();
    for (std::size_t n = 0; n < bytes.size(); ++n) {
        const std::span<const std::uint8_t> cut(bytes.data(), n);
        CHECK_FALSE(parse_gguf(cut).has_value());  // every prefix is truncated somewhere
    }
    auto bad = bytes;
    bad[0] = 'X';
    CHECK(parse_gguf(bad).error() == GgufError::BadMagic);
    auto v2 = bytes;
    v2[4] = 2;
    CHECK(parse_gguf(v2).error() == GgufError::UnsupportedVersion);
}

TEST_CASE("absurd counts and sizes are refused before allocating") {
    Writer w;
    w.num(kMagic).num<std::uint32_t>(3).num<std::uint64_t>(0).num<std::uint64_t>(~0ULL);
    CHECK(parse_gguf(w.out).error() == GgufError::TooLarge);

    Writer s;
    s.num(kMagic).num<std::uint32_t>(3).num<std::uint64_t>(0).num<std::uint64_t>(1);
    s.num<std::uint64_t>(~0ULL);  // a key claiming 2^64 - 1 bytes
    CHECK(parse_gguf(s.out).error() == GgufError::Truncated);
}

TEST_CASE("duplicate keys, unknown value types and out-of-range tensors are refused") {
    Writer d;
    d.num(kMagic).num<std::uint32_t>(3).num<std::uint64_t>(0).num<std::uint64_t>(2);
    d.str("k").num<std::uint32_t>(4).num<std::uint32_t>(1);
    d.str("k").num<std::uint32_t>(4).num<std::uint32_t>(2);
    CHECK(parse_gguf(d.out).error() == GgufError::DuplicateKey);

    Writer u;
    u.num(kMagic).num<std::uint32_t>(3).num<std::uint64_t>(0).num<std::uint64_t>(1);
    u.str("k").num<std::uint32_t>(99).num<std::uint32_t>(1);
    CHECK(parse_gguf(u.out).error() == GgufError::BadValueType);

    Writer t;  // a 4x4 F32 tensor with no data behind it
    t.num(kMagic).num<std::uint32_t>(3).num<std::uint64_t>(1).num<std::uint64_t>(0);
    t.str("w")
        .num<std::uint32_t>(2)
        .num<std::uint64_t>(4)
        .num<std::uint64_t>(4)
        .num<std::uint32_t>(0)
        .num<std::uint64_t>(0);
    t.pad_to(32);
    CHECK(parse_gguf(t.out).error() == GgufError::TensorOutOfRange);
}

TEST_CASE("only F32 tensors are read; other types are reported, not guessed") {
    Writer w;
    w.num(kMagic).num<std::uint32_t>(3).num<std::uint64_t>(1).num<std::uint64_t>(0);
    w.str("h").num<std::uint32_t>(1).num<std::uint64_t>(2).num<std::uint32_t>(1).num<std::uint64_t>(0);  // F16
    w.pad_to(32);
    w.num<std::uint16_t>(0).num<std::uint16_t>(0);
    auto f = parse_gguf(w.out);
    REQUIRE(f.has_value());
    CHECK(f->tensors.front().type == GgmlType::F16);
    CHECK(read_f32_tensor(*f, w.out, "h").error() == GgufError::UnsupportedTensorType);
}

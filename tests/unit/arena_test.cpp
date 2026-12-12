#include "aios/nn/arena.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <doctest/doctest.h>

using aios::nn::Arena;
using aios::nn::ArenaError;
using aios::nn::Shape;

TEST_CASE("allocations are aligned, zeroed and carved from the caller's buffer") {
    alignas(64) std::array<std::byte, 1024> buf{};
    buf.fill(std::byte{0xAB});
    Arena arena(buf);
    CHECK(arena.capacity() == 1024);
    const auto a = arena.allocate<float>(3);
    REQUIRE(a.has_value());
    CHECK(a->size() == 3);
    for (const float v : *a) {
        CHECK(v == 0.0F);
    }
    const auto b = arena.allocate<float>(5);
    REQUIRE(b.has_value());
    CHECK(reinterpret_cast<std::uintptr_t>(b->data()) % Arena::kAlignment == 0);
    CHECK(reinterpret_cast<const std::byte*>(b->data()) >= buf.data());
    CHECK(reinterpret_cast<const std::byte*>(b->data() + b->size()) <= buf.data() + buf.size());
    CHECK(arena.used() == 2 * Arena::kAlignment);  // 12 and 20 bytes, each rounded up to 64
}

TEST_CASE("exhaustion and size overflow are reported, not thrown, and leave the arena unchanged") {
    alignas(64) std::array<std::byte, 256> buf{};
    Arena arena(buf);
    REQUIRE(arena.allocate<float>(32).has_value());  // 128 bytes
    const std::size_t before = arena.used();
    CHECK(arena.allocate<float>(64).error() == ArenaError::OutOfMemory);
    CHECK(arena.allocate<float>(std::numeric_limits<std::size_t>::max() / 2).error() == ArenaError::OutOfMemory);
    CHECK(arena.used() == before);
    CHECK(arena.allocate<float>(32).has_value());  // exactly fills the rest
    CHECK(arena.allocate<float>(1).error() == ArenaError::OutOfMemory);
}

TEST_CASE("marks roll back scratch allocations; the high-water mark remembers the peak") {
    alignas(64) std::array<std::byte, 512> buf{};
    Arena arena(buf);
    REQUIRE(arena.allocate<float>(16).has_value());
    const Arena::Mark m = arena.mark();
    REQUIRE(arena.allocate<float>(64).has_value());
    CHECK(arena.high_water() == 64 + 256);
    arena.release(m);
    CHECK(arena.used() == 64);
    CHECK(arena.high_water() == 64 + 256);
    CHECK_THROWS_AS(arena.release(Arena::Mark{1000}), std::invalid_argument);
    CHECK_THROWS_AS(arena.release(Arena::Mark{1}), std::invalid_argument);  // in range but unaligned
    CHECK(arena.used() == 64);
    arena.reset();
    CHECK(arena.used() == 0);
}

TEST_CASE("an unaligned buffer is aligned up before the first allocation") {
    alignas(64) std::array<std::byte, 256> buf{};
    Arena arena(std::span<std::byte>(buf).subspan(1));
    CHECK(arena.capacity() == 192);  // 255 bytes, minus 63 to reach the next 64-byte boundary
    const auto a = arena.allocate<float>(1);
    REQUIRE(a.has_value());
    CHECK(reinterpret_cast<std::uintptr_t>(a->data()) % Arena::kAlignment == 0);
}

TEST_CASE("tensor views allocate numel floats and carry their shape") {
    alignas(64) std::array<std::byte, 1024> buf{};
    Arena arena(buf);
    const auto t = aios::nn::make_view(arena, Shape{3, 4});
    REQUIRE(t.has_value());
    CHECK(t->shape == Shape{3, 4});
    CHECK(t->data.size() == 12);
    t->at(2, 3) = 5.0F;
    CHECK(t->data[11] == 5.0F);
    CHECK_THROWS_AS((void)t->at(3, 0), std::out_of_range);
    CHECK(aios::nn::make_view(arena, Shape{100, 100}).error() == ArenaError::OutOfMemory);
    aios::nn::TensorView bad{.shape = Shape{2, 2}, .data = t->data.first(1)};  // shape and storage disagree
    CHECK_THROWS_AS((void)bad.at(1, 1), std::out_of_range);
}

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include <doctest/doctest.h>

#include "aios/nn/arena.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/rng.hpp"

using namespace aios::nn;

namespace {

Tensor random_tensor(Shape shape, std::uint64_t seed) {
    SplitMix64 rng(seed);
    Tensor t(shape);
    for (float& x : t.data()) x = (rng.uniform() * 2.0F) - 1.0F;
    return t;
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) return false;
    }
    return true;
}

}  // namespace

TEST_CASE("arena kernels are bit-identical to the Tensor kernels") {
    alignas(64) std::array<std::byte, 64 * 1024> buffer{};
    Arena arena(buffer);
    const Tensor a = random_tensor(Shape{7, 33}, 1);
    const Tensor b = random_tensor(Shape{7, 33}, 2);
    const Tensor w = random_tensor(Shape{33, 5}, 3);

    const TensorView sum = *make_view(arena, Shape{7, 33});
    REQUIRE(ref::add_into(view_of(a), view_of(b), sum).has_value());
    CHECK(same_bits(sum.data, ref::add(a, b)->data()));

    const TensorView prod = *make_view(arena, Shape{7, 33});
    REQUIRE(ref::mul_into(view_of(a), view_of(b), prod).has_value());
    CHECK(same_bits(prod.data, ref::mul(a, b)->data()));

    const TensorView scaled = *make_view(arena, Shape{7, 33});
    REQUIRE(ref::scale_into(view_of(a), 0.3F, scaled).has_value());
    CHECK(same_bits(scaled.data, ref::scale(a, 0.3F).data()));

    const TensorView rectified = *make_view(arena, Shape{7, 33});
    REQUIRE(ref::relu_into(view_of(a), rectified).has_value());
    CHECK(same_bits(rectified.data, ref::relu(a).data()));

    const TensorView product = *make_view(arena, Shape{7, 5});
    REQUIRE(ref::matmul_into(view_of(a), view_of(w), product).has_value());
    CHECK(same_bits(product.data, ref::matmul(a, w)->data()));

    const TensorView flipped = *make_view(arena, Shape{33, 7});
    REQUIRE(ref::transpose_into(view_of(a), flipped).has_value());
    CHECK(same_bits(flipped.data, ref::transpose(a)->data()));
}

TEST_CASE("elementwise kernels may write in place") {
    Tensor a = random_tensor(Shape{3, 4}, 4);
    const Tensor b = random_tensor(Shape{3, 4}, 5);
    const Tensor expected = *ref::add(a, b);
    REQUIRE(ref::add_into(view_of(a), view_of(b), view_of(a)).has_value());
    CHECK(same_bits(a.data(), expected.data()));
    const Tensor rectified = ref::relu(a);
    REQUIRE(ref::relu_into(view_of(a), view_of(a)).has_value());
    CHECK(same_bits(a.data(), rectified.data()));
}

TEST_CASE("arena kernels reject wrong output shapes, malformed views and overlapping outputs") {
    Tensor a = random_tensor(Shape{2, 3}, 6);
    const Tensor w = random_tensor(Shape{3, 2}, 7);
    Tensor out(Shape{2, 2});
    Tensor wide(Shape{2, 3});
    CHECK(ref::add_into(view_of(a), view_of(a), view_of(out)).error() == TensorError::ShapeMismatch);
    CHECK(ref::relu_into(view_of(a), view_of(out)).error() == TensorError::ShapeMismatch);
    CHECK(ref::matmul_into(view_of(a), view_of(w), view_of(wide)).error() == TensorError::ShapeMismatch);
    CHECK(ref::matmul_into(view_of(w), view_of(w), view_of(out)).error() == TensorError::ShapeMismatch);
    CHECK(ref::transpose_into(view_of(a), view_of(wide)).error() == TensorError::ShapeMismatch);

    const ConstTensorView short_storage{.shape = Shape{2, 3}, .data = a.data().first(5)};
    CHECK(ref::scale_into(short_storage, 2.0F, view_of(wide)).error() == TensorError::ShapeMismatch);
    const TensorView short_out{.shape = Shape{2, 3}, .data = wide.data().first(5)};
    CHECK(ref::relu_into(view_of(a), short_out).error() == TensorError::ShapeMismatch);

    // matmul and transpose read inputs after writing outputs, so an overlapping output is refused.
    Tensor square = random_tensor(Shape{3, 3}, 8);
    CHECK(ref::matmul_into(view_of(square), view_of(square), view_of(square)).error() == TensorError::Overlap);
    CHECK(ref::transpose_into(view_of(square), view_of(square)).error() == TensorError::Overlap);
    const TensorView shifted{.shape = Shape{2, 2}, .data = square.data().subspan(1, 4)};
    const ConstTensorView head{.shape = Shape{2, 2}, .data = square.data().first(4)};
    CHECK(ref::matmul_into(head, head, shifted).error() == TensorError::Overlap);
    // Elementwise kernels allow exact aliasing only, never a shifted overlap.
    CHECK(ref::relu_into(head, shifted).error() == TensorError::Overlap);
}

TEST_CASE("arena kernels need no heap: everything fits in a fixed stack buffer") {
    alignas(64) std::array<std::byte, 4096> buffer{};
    Arena arena(buffer);
    const TensorView a = *make_view(arena, Shape{4, 4});
    const TensorView b = *make_view(arena, Shape{4, 4});
    const TensorView c = *make_view(arena, Shape{4, 4});
    for (std::size_t i = 0; i < 16; ++i) {
        a.data[i] = static_cast<float>(i);
        b.data[i] = i % 5 == 0 ? 1.0F : 0.0F;
    }
    REQUIRE(ref::matmul_into(to_const(a), to_const(b), c).has_value());
    CHECK(same_bits(c.data, a.data));  // b is the identity: ones at flat 0, 5, 10, 15
    CHECK(arena.used() == 3 * Arena::kAlignment);
}

TEST_CASE("empty views with huge dimensions are checked without overflow or long loops") {
    constexpr std::size_t kHuge = std::numeric_limits<std::size_t>::max();
    const ConstTensorView tall{.shape = Shape{kHuge, 0}, .data = {}};
    const ConstTensorView flat{.shape = Shape{0, 2}, .data = {}};
    const TensorView out{.shape = Shape{0, 2}, .data = {}};
    CHECK(ref::matmul_into(tall, flat, out).error() == TensorError::ShapeMismatch);
    const TensorView wide{.shape = Shape{0, kHuge}, .data = {}};
    CHECK(ref::transpose_into(tall, wide).has_value());  // constant time: nothing to move
}

TEST_CASE("elementwise ops return the canonical NaN whatever the input payload (M5.26)") {
    const float payload = std::bit_cast<float>(0xffc12345U);    // negative quiet NaN with a payload
    const float signaling = std::bit_cast<float>(0x7f800001U);  // signaling NaN
    const float inf = std::numeric_limits<float>::infinity();
    Tensor a(Shape{5});
    Tensor b(Shape{5});
    const std::array<float, 5> av{payload, 1.0F, signaling, inf, 0.0F};
    const std::array<float, 5> bv{1.0F, payload, 2.0F, 0.0F, inf};  // inf * 0 and 0 * inf make fresh NaNs
    for (std::size_t i = 0; i < av.size(); ++i) {
        a.data()[i] = av.at(i);
        b.data()[i] = bv.at(i);
    }
    auto bits = [](float x) { return std::bit_cast<std::uint32_t>(x); };
    const Tensor sum = *ref::add(a, b);
    const Tensor product = *ref::mul(a, b);
    const Tensor scaled = ref::scale(a, -2.0F);
    const Tensor nan_scaled = ref::scale(b, std::numeric_limits<float>::quiet_NaN());
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(bits(sum.data()[i]) == 0x7fc00000U);
        CHECK(bits(product.data()[i]) == 0x7fc00000U);
    }
    CHECK(bits(product.data()[3]) == 0x7fc00000U);
    CHECK(bits(product.data()[4]) == 0x7fc00000U);
    CHECK(bits(scaled.data()[0]) == 0x7fc00000U);
    CHECK(bits(scaled.data()[2]) == 0x7fc00000U);
    CHECK(scaled.data()[1] == -2.0F);
    for (const float v : nan_scaled.data()) {
        CHECK(bits(v) == 0x7fc00000U);
    }
    const Tensor r = ref::relu(a);
    CHECK(bits(r.data()[0]) == 0U);  // NaN is not > 0, so relu gives +0: no NaN escapes
    CHECK(bits(r.data()[2]) == 0U);
}

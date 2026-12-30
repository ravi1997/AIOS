#include "aios/nn/tensor.hpp"

#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

#include <doctest/doctest.h>

#include "aios/nn/reduce.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/rng.hpp"

using namespace aios::nn;

TEST_CASE("shape reports rank and element count") {
    const Shape s{2, 3, 4};
    CHECK(s.rank() == 3);
    CHECK(s.numel() == 24);
    CHECK(s[1] == 3);
    CHECK(Shape{}.numel() == 1);  // a scalar
    CHECK(Shape{2, 3} == Shape{2, 3});
    CHECK(Shape{2, 3} != Shape{3, 2});
    CHECK(Shape{4, 0, 7}.numel() == 0);
    CHECK_THROWS_AS(Shape({1, 2, 3, 4, 5}), std::length_error);
    const std::size_t big = std::size_t{1} << 40U;
    CHECK_THROWS_AS(Shape({big, big}), std::length_error);
}

TEST_CASE("at checks each coordinate, not just the flat offset") {
    Tensor t(Shape{2, 3});
    CHECK_THROWS_AS((void)t.at(0, 3), std::out_of_range);
    CHECK_THROWS_AS((void)t.at(2, 0), std::out_of_range);
    Tensor v(Shape{6});
    CHECK_THROWS_AS((void)v.at(0, 0), std::out_of_range);
}

TEST_CASE("a moved-from tensor is empty and consistent") {
    Tensor a = *Tensor::from(Shape{2}, {1, 2});
    Tensor b = std::move(a);
    CHECK(b.numel() == 2);
    CHECK(a.shape() == Shape{0});  // NOLINT(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
    CHECK(a.numel() == 0);         // NOLINT(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
    Tensor c(Shape{3});
    c = std::move(b);
    CHECK(c.shape() == Shape{2});
    CHECK(b.numel() == b.shape().numel());  // NOLINT(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
    Tensor d(Shape{1});
    d = c;
    CHECK(bit_equal(d, c));
}

TEST_CASE("empty operands give correctly shaped results") {
    CHECK(ref::matmul(Tensor(Shape{3, 0}), Tensor(Shape{0, 2}))->shape() == Shape{3, 2});
    CHECK(ref::sum(*ref::matmul(Tensor(Shape{3, 0}), Tensor(Shape{0, 2}))) == 0.0F);
    CHECK(ref::matmul(Tensor(Shape{3, 4}), Tensor(Shape{4, 0}))->numel() == 0);
    CHECK(ref::transpose(Tensor(Shape{5, 0}))->shape() == Shape{0, 5});
}

TEST_CASE("a new tensor is zero filled and row major") {
    Tensor t(Shape{2, 3});
    CHECK(t.numel() == 6);
    for (const float v : t.data()) CHECK(v == 0.0F);
    t.at(1, 2) = 5.0F;
    CHECK(t.data()[5] == 5.0F);
    t.at(0, 1) = 7.0F;
    CHECK(t.data()[1] == 7.0F);
}

TEST_CASE("tensor from values checks the element count") {
    auto ok = Tensor::from(Shape{2, 2}, {1, 2, 3, 4});
    REQUIRE(ok.has_value());
    CHECK(ok->at(1, 0) == 3.0F);
    auto bad = Tensor::from(Shape{2, 2}, {1, 2, 3});
    REQUIRE_FALSE(bad.has_value());
    CHECK(bad.error() == TensorError::ShapeMismatch);
}

TEST_CASE("bit_equal compares bit patterns, so NaN equals the same NaN and -0 differs from +0") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto a = *Tensor::from(Shape{2}, {nan, 0.0F});
    auto b = *Tensor::from(Shape{2}, {nan, 0.0F});
    auto c = *Tensor::from(Shape{2}, {nan, -0.0F});
    CHECK(bit_equal(a, b));
    CHECK_FALSE(bit_equal(a, c));
    CHECK_FALSE(bit_equal(a, *Tensor::from(Shape{1, 2}, {nan, 0.0F})));
}

TEST_CASE("elementwise add and mul require equal shapes") {
    auto a = *Tensor::from(Shape{3}, {1, 2, 3});
    auto b = *Tensor::from(Shape{3}, {10, 20, 30});
    auto sum = ref::add(a, b);
    REQUIRE(sum.has_value());
    CHECK(bit_equal(*sum, *Tensor::from(Shape{3}, {11, 22, 33})));
    auto prod = ref::mul(a, b);
    REQUIRE(prod.has_value());
    CHECK(bit_equal(*prod, *Tensor::from(Shape{3}, {10, 40, 90})));
    CHECK(ref::add(a, Tensor(Shape{4})).error() == TensorError::ShapeMismatch);
}

TEST_CASE("scale and relu") {
    auto a = *Tensor::from(Shape{4}, {-2, -0.5F, 0, 3});
    CHECK(bit_equal(ref::scale(a, 2.0F), *Tensor::from(Shape{4}, {-4, -1, 0, 6})));
    CHECK(bit_equal(ref::relu(a), *Tensor::from(Shape{4}, {0, 0, 0, 3})));
}

TEST_CASE("matmul of 2x3 by 3x2") {
    auto a = *Tensor::from(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
    auto b = *Tensor::from(Shape{3, 2}, {7, 8, 9, 10, 11, 12});
    auto c = ref::matmul(a, b);
    REQUIRE(c.has_value());
    CHECK(c->shape() == Shape{2, 2});
    CHECK(bit_equal(*c, *Tensor::from(Shape{2, 2}, {58, 64, 139, 154})));
    CHECK(ref::matmul(a, a).error() == TensorError::ShapeMismatch);
    CHECK(ref::matmul(Tensor(Shape{3}), b).error() == TensorError::RankMismatch);
}

TEST_CASE("matmul uses the canonical dot with separate multiply and add rounding") {
    // 1e8, 1, -1e8 sit in lanes 0..2; the fold adds lane 2 to lane 0 first: (1e8 + -1e8) + 1 = 1.
    // Left-to-right order would give (1e8 + 1) + -1e8 = 0.
    auto a = *Tensor::from(Shape{1, 3}, {1e8F, 1.0F, -1e8F});
    auto b = *Tensor::from(Shape{3, 1}, {1, 1, 1});
    CHECK(ref::matmul(a, b)->data()[0] == 1.0F);
    // Lanes 0..2 hold 1e8, -1e8, 1; the fold gives (1e8 + 1) + -1e8 = 0, where left to right gives 1.
    auto a2 = *Tensor::from(Shape{1, 3}, {1e8F, -1e8F, 1.0F});
    CHECK(ref::matmul(a2, b)->data()[0] == 0.0F);

    // No FMA contraction: lane 0 holds -p, then adds x*x (element 16), which must round first and give 0.
    // A fused multiply-add would keep the low bits of x*x and give 2^-24.
    const float x = 1.0F + 0x1p-12F;
    const float p = x * x;
    Tensor u(Shape{1, kReduceLanes + 1});
    Tensor v(Shape{kReduceLanes + 1, 1});
    u.data()[0] = -p;
    v.data()[0] = 1.0F;
    u.data()[kReduceLanes] = x;
    v.data()[kReduceLanes] = x;
    CHECK(std::bit_cast<std::uint32_t>(ref::matmul(u, v)->data()[0]) == 0U);
}

TEST_CASE("tensor sum uses the canonical order") {
    auto a = *Tensor::from(Shape{3}, {1e8F, 1.0F, -1e8F});
    CHECK(ref::sum(a) == 1.0F);
    CHECK(ref::sum(*Tensor::from(Shape{3}, {1e8F, -1e8F, 1.0F})) == 0.0F);  // the fold, not left to right
    auto b = *Tensor::from(Shape{2, 2}, {1, 2, 3, 4});
    CHECK(ref::sum(b) == 10.0F);
}

TEST_CASE("transpose swaps the two axes of a matrix") {
    auto a = *Tensor::from(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
    auto t = ref::transpose(a);
    REQUIRE(t.has_value());
    CHECK(t->shape() == Shape{3, 2});
    CHECK(bit_equal(*t, *Tensor::from(Shape{3, 2}, {1, 4, 2, 5, 3, 6})));
    CHECK(ref::transpose(Tensor(Shape{3})).error() == TensorError::RankMismatch);
}

TEST_CASE("sparse_matmul skips the zero entries of a and equals matmul bit for bit (M5.125)") {
    struct Case {
        std::size_t m, k, n;
    };
    SplitMix64 rng(125);
    // k = 5000 crosses a reduction block; n = 1 and k = 3 are the narrow edges.
    for (const Case c : {Case{1, 128, 24}, Case{3, 37, 7}, Case{2, 5000, 3}, Case{4, 3, 1}, Case{1, 16, 5}}) {
        Tensor a(Shape{c.m, c.k});
        Tensor b(Shape{c.k, c.n});
        for (float& v : a.data()) {
            const float u = rng.uniform();
            // About one entry in six is nonzero; the zeros carry both signs.
            v = u < 0.83F ? (u < 0.41F ? -0.0F : 0.0F) : ((u * 2e3F) - 1.8e3F);
        }
        for (float& v : b.data()) {
            v = (rng.uniform() * 2.0F) - 1.0F;
        }
        b.data()[0] = 1e30F;  // a huge term that later terms of the same lane cannot move
        const auto dense = ref::matmul(a, b);
        const auto sparse = ref::sparse_matmul(a, b);
        REQUIRE(dense.has_value());
        REQUIRE(sparse.has_value());
        CHECK(bit_equal(*sparse, *dense));
    }

    // An all-zero row gives +0 on every output, as the empty sum does.
    const Tensor zeros(Shape{1, 4});
    const auto ones = *Tensor::from(Shape{4, 2}, {1, 1, 1, 1, 1, 1, 1, 1});
    CHECK(bit_equal(*ref::sparse_matmul(zeros, ones), *ref::matmul(zeros, ones)));
    CHECK(std::bit_cast<std::uint32_t>(ref::sparse_matmul(zeros, ones)->data()[0]) == 0U);

    // A NaN in a is a nonzero term, so it is kept and canonicalised like matmul's.
    auto nan_row = *Tensor::from(Shape{1, 2}, {std::numeric_limits<float>::quiet_NaN(), 0.0F});
    const auto col = *Tensor::from(Shape{2, 1}, {1, 1});
    CHECK(bit_equal(*ref::sparse_matmul(nan_row, col), *ref::matmul(nan_row, col)));

    // The same shape errors as matmul.
    CHECK(ref::sparse_matmul(ones, ones).error() == TensorError::ShapeMismatch);
    CHECK(ref::sparse_matmul(Tensor(Shape{3}), ones).error() == TensorError::RankMismatch);
    CHECK(ref::sparse_matmul(Tensor(Shape{2, 0}), Tensor(Shape{0, 3}))->numel() == 6);
    // Zero output columns or an empty batch: no weight is read, the shapes match matmul's (review of #1387).
    const auto one = *Tensor::from(Shape{1, 1}, {1.0F});
    const Tensor no_cols(Shape{1, 0});
    CHECK(bit_equal(*ref::sparse_matmul(one, no_cols), *ref::matmul(one, no_cols)));
    const Tensor no_rows(Shape{0, 4});
    CHECK(bit_equal(*ref::sparse_matmul(no_rows, ones), *ref::matmul(no_rows, ones)));
}

TEST_CASE("all_finite is false for any infinity or NaN (M5.125)") {
    auto t = *Tensor::from(Shape{3}, {1, -0.0F, 3e38F});
    CHECK(ref::all_finite(t));
    t.data()[1] = std::numeric_limits<float>::infinity();
    CHECK_FALSE(ref::all_finite(t));
    t.data()[1] = -std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(ref::all_finite(t));
    CHECK(ref::all_finite(Tensor(Shape{0})));
}

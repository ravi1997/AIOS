#include "aios/nn/graph.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include <doctest/doctest.h>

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

struct Mlp {
    Graph g;
    NodeId x, w, bias, y;
};

/// y = relu(x @ w + bias) * 0.5, the shape of one dense layer.
Mlp dense_layer() {
    Mlp m;
    m.x = m.g.input(Shape{4, 16});
    m.w = m.g.input(Shape{16, 8});
    m.bias = m.g.input(Shape{4, 8});
    const NodeId h = *m.g.matmul(m.x, m.w);
    const NodeId z = *m.g.add(h, m.bias);
    m.y = *m.g.scale(*m.g.relu(z), 0.5F);
    return m;
}

}  // namespace

TEST_CASE("shapes are inferred as nodes are added") {
    Mlp m = dense_layer();
    CHECK(m.g.size() == 7);
    CHECK(m.g.input_count() == 3);
    CHECK(*m.g.shape(m.y) == Shape{4, 8});
    CHECK(*m.g.kind(m.y) == OpKind::Scale);
    const NodeId t = *m.g.transpose(m.w);
    CHECK(*m.g.shape(t) == Shape{8, 16});
}

TEST_CASE("a graph runs in an arena and matches the reference kernels bit for bit") {
    const Mlp m = dense_layer();
    const Tensor x = random_tensor(Shape{4, 16}, 1);
    const Tensor w = random_tensor(Shape{16, 8}, 2);
    const Tensor bias = random_tensor(Shape{4, 8}, 3);
    const std::array<ConstTensorView, 3> inputs{view_of(x), view_of(w), view_of(bias)};

    std::vector<std::byte> buffer(m.g.arena_bytes() + Arena::kAlignment);  // slack for alignment
    Arena arena(buffer);
    const auto y = m.g.execute(arena, inputs, m.y);
    REQUIRE(y.has_value());
    CHECK(y->shape == Shape{4, 8});
    CHECK(arena.used() <= m.g.arena_bytes());

    const Tensor expected = ref::scale(ref::relu(*ref::add(*ref::matmul(x, w), bias)), 0.5F);
    CHECK(same_bits(y->data, expected.data()));

    arena.reset();  // same graph, same inputs, same bits
    CHECK(same_bits(m.g.execute(arena, inputs, m.y)->data, expected.data()));
}

TEST_CASE("an input node can be the output") {
    Graph g;
    const NodeId x = g.input(Shape{2, 2});
    const Tensor t = random_tensor(Shape{2, 2}, 4);
    const std::array<ConstTensorView, 1> inputs{view_of(t)};
    std::array<std::byte, 1024> buffer{};
    Arena arena(buffer);
    CHECK(same_bits(g.execute(arena, inputs, x)->data, t.data()));
}

TEST_CASE("building rejects unknown nodes and shapes that do not fit") {
    Graph g;
    const NodeId a = g.input(Shape{2, 3});
    const NodeId b = g.input(Shape{3, 2});
    const NodeId v = g.input(Shape{3});
    CHECK(g.add(a, b).error() == GraphError::ShapeMismatch);
    CHECK(g.mul(a, b).error() == GraphError::ShapeMismatch);
    CHECK(g.matmul(a, a).error() == GraphError::ShapeMismatch);
    CHECK(g.matmul(a, v).error() == GraphError::RankMismatch);
    CHECK(g.transpose(v).error() == GraphError::RankMismatch);
    CHECK(g.relu(NodeId{99}).error() == GraphError::UnknownNode);
    CHECK(g.add(a, NodeId{99}).error() == GraphError::UnknownNode);
    CHECK(g.shape(NodeId{99}).error() == GraphError::UnknownNode);
    CHECK(g.kind(NodeId{99}).error() == GraphError::UnknownNode);
    // Operands that each fit can still give an output whose element count overflows.
    const NodeId tall = g.input(Shape{std::numeric_limits<std::size_t>::max(), 0});
    const NodeId flat = g.input(Shape{0, 2});
    CHECK(g.matmul(tall, flat).error() == GraphError::ShapeMismatch);
    CHECK(g.size() == 5);  // failed builds add nothing
}

TEST_CASE("execute rejects bad inputs and a full arena, and rolls the arena back") {
    const Mlp m = dense_layer();
    const Tensor x = random_tensor(Shape{4, 16}, 1);
    const Tensor w = random_tensor(Shape{16, 8}, 2);
    const Tensor bias = random_tensor(Shape{4, 8}, 3);
    std::vector<std::byte> buffer(m.g.arena_bytes() + Arena::kAlignment);
    Arena arena(buffer);

    const std::array<ConstTensorView, 2> too_few{view_of(x), view_of(w)};
    CHECK(m.g.execute(arena, too_few, m.y).error() == GraphError::BadInputs);
    const std::array<ConstTensorView, 3> wrong_shape{view_of(w), view_of(w), view_of(bias)};
    CHECK(m.g.execute(arena, wrong_shape, m.y).error() == GraphError::BadInputs);
    const ConstTensorView short_x{.shape = Shape{4, 16}, .data = x.data().first(10)};
    const std::array<ConstTensorView, 3> short_storage{short_x, view_of(w), view_of(bias)};
    CHECK(m.g.execute(arena, short_storage, m.y).error() == GraphError::BadInputs);
    const std::array<ConstTensorView, 3> good{view_of(x), view_of(w), view_of(bias)};
    CHECK(m.g.execute(arena, good, NodeId{99}).error() == GraphError::UnknownNode);
    CHECK(arena.used() == 0);

    std::array<std::byte, 256> small{};
    Arena tiny(small);
    CHECK(m.g.execute(tiny, good, m.y).error() == GraphError::OutOfMemory);
    CHECK(tiny.used() == 0);
}

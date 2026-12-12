#include "aios/nn/graph.hpp"

#include <limits>

#include "aios/nn/reference_ops.hpp"

namespace aios::nn {
namespace {

/// Where a node's value lives during one execute(). Plain data so the arena can hold the table.
struct Slot {
    const float* data;
    std::size_t size;
};

/// Bytes an Arena consumes for n objects of `size` bytes: rounded up to its alignment, saturating.
std::size_t rounded_bytes(std::size_t n, std::size_t size) noexcept {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    if (n > (kMax - Arena::kAlignment) / size) {
        return kMax;
    }
    const std::size_t bytes = n * size;
    return bytes + ((Arena::kAlignment - (bytes % Arena::kAlignment)) % Arena::kAlignment);
}

std::size_t saturating_add(std::size_t a, std::size_t b) noexcept {
    std::size_t s = 0;
    return __builtin_add_overflow(a, b, &s) ? std::numeric_limits<std::size_t>::max() : s;
}

GraphError from(TensorError e) noexcept {
    return e == TensorError::RankMismatch ? GraphError::RankMismatch : GraphError::ShapeMismatch;
}

}  // namespace

NodeId Graph::push(Node node) {
    nodes_.push_back(node);
    return NodeId{static_cast<std::uint32_t>(nodes_.size() - 1)};
}

NodeId Graph::input(Shape shape) {
    ++input_count_;
    return push(Node{.op = OpKind::Input, .a = 0, .b = 0, .scalar = 0.0F, .shape = shape});
}

std::expected<NodeId, GraphError> Graph::add(NodeId a, NodeId b) {
    if (!known(a) || !known(b)) {
        return std::unexpected(GraphError::UnknownNode);
    }
    if (nodes_[a.index].shape != nodes_[b.index].shape) {
        return std::unexpected(GraphError::ShapeMismatch);
    }
    return push(Node{.op = OpKind::Add, .a = a.index, .b = b.index, .scalar = 0.0F, .shape = nodes_[a.index].shape});
}

std::expected<NodeId, GraphError> Graph::mul(NodeId a, NodeId b) {
    if (!known(a) || !known(b)) {
        return std::unexpected(GraphError::UnknownNode);
    }
    if (nodes_[a.index].shape != nodes_[b.index].shape) {
        return std::unexpected(GraphError::ShapeMismatch);
    }
    return push(Node{.op = OpKind::Mul, .a = a.index, .b = b.index, .scalar = 0.0F, .shape = nodes_[a.index].shape});
}

std::expected<NodeId, GraphError> Graph::scale(NodeId a, float s) {
    if (!known(a)) {
        return std::unexpected(GraphError::UnknownNode);
    }
    return push(Node{.op = OpKind::Scale, .a = a.index, .b = 0, .scalar = s, .shape = nodes_[a.index].shape});
}

std::expected<NodeId, GraphError> Graph::relu(NodeId a) {
    if (!known(a)) {
        return std::unexpected(GraphError::UnknownNode);
    }
    return push(Node{.op = OpKind::Relu, .a = a.index, .b = 0, .scalar = 0.0F, .shape = nodes_[a.index].shape});
}

std::expected<NodeId, GraphError> Graph::matmul(NodeId a, NodeId b) {
    if (!known(a) || !known(b)) {
        return std::unexpected(GraphError::UnknownNode);
    }
    const Shape& x = nodes_[a.index].shape;
    const Shape& y = nodes_[b.index].shape;
    if (x.rank() != 2 || y.rank() != 2) {
        return std::unexpected(GraphError::RankMismatch);
    }
    std::size_t count = 0;
    if (x[1] != y[0] || __builtin_mul_overflow(x[0], y[1], &count)) {
        return std::unexpected(GraphError::ShapeMismatch);  // checked before Shape{} could throw
    }
    return push(Node{.op = OpKind::MatMul, .a = a.index, .b = b.index, .scalar = 0.0F, .shape = Shape{x[0], y[1]}});
}

std::expected<NodeId, GraphError> Graph::transpose(NodeId a) {
    if (!known(a)) {
        return std::unexpected(GraphError::UnknownNode);
    }
    const Shape& x = nodes_[a.index].shape;
    if (x.rank() != 2) {
        return std::unexpected(GraphError::RankMismatch);
    }
    return push(Node{.op = OpKind::Transpose, .a = a.index, .b = 0, .scalar = 0.0F, .shape = Shape{x[1], x[0]}});
}

std::expected<Shape, GraphError> Graph::shape(NodeId n) const {
    if (!known(n)) {
        return std::unexpected(GraphError::UnknownNode);
    }
    return nodes_[n.index].shape;
}

std::expected<OpKind, GraphError> Graph::kind(NodeId n) const {
    if (!known(n)) {
        return std::unexpected(GraphError::UnknownNode);
    }
    return nodes_[n.index].op;
}

std::size_t Graph::arena_bytes() const noexcept {
    std::size_t total = rounded_bytes(nodes_.size(), sizeof(Slot));
    for (const Node& node : nodes_) {
        if (node.op != OpKind::Input) {
            total = saturating_add(total, rounded_bytes(node.shape.numel(), sizeof(float)));
        }
    }
    return total;
}

std::expected<ConstTensorView, GraphError> Graph::execute(Arena& arena, std::span<const ConstTensorView> inputs,
                                                          NodeId output) const {
    if (!known(output)) {
        return std::unexpected(GraphError::UnknownNode);
    }
    if (inputs.size() != input_count_) {
        return std::unexpected(GraphError::BadInputs);
    }

    // Check every input, even ones the requested output does not read, so binding never depends on
    // which node is asked for.
    std::size_t k = 0;
    for (const Node& node : nodes_) {
        if (node.op == OpKind::Input) {
            const ConstTensorView& in = inputs[k++];
            if (in.shape != node.shape || in.data.size() != node.shape.numel()) {
                return std::unexpected(GraphError::BadInputs);
            }
        }
    }

    const Arena::Mark start = arena.mark();
    const auto fail = [&](GraphError e) -> std::expected<ConstTensorView, GraphError> {
        arena.release(start);
        return std::unexpected(e);
    };
    auto slots = arena.allocate<Slot>(nodes_.size());
    if (!slots) {
        return fail(GraphError::OutOfMemory);
    }
    const auto view = [&](std::uint32_t i) {
        return ConstTensorView{.shape = nodes_[i].shape, .data = {(*slots)[i].data, (*slots)[i].size}};
    };

    std::size_t next_input = 0;
    // Creation order is a topological order, and nothing after `output` can affect it.
    for (std::uint32_t i = 0; i <= output.index; ++i) {
        const Node& node = nodes_[i];
        if (node.op == OpKind::Input) {
            const ConstTensorView& in = inputs[next_input++];
            (*slots)[i] = Slot{.data = in.data.data(), .size = in.data.size()};
            continue;
        }
        auto storage = arena.allocate<float>(node.shape.numel());
        if (!storage) {
            return fail(GraphError::OutOfMemory);
        }
        const TensorView out{.shape = node.shape, .data = *storage};
        std::expected<void, TensorError> r;
        switch (node.op) {
            case OpKind::Add: r = ref::add_into(view(node.a), view(node.b), out); break;
            case OpKind::Mul: r = ref::mul_into(view(node.a), view(node.b), out); break;
            case OpKind::Scale: r = ref::scale_into(view(node.a), node.scalar, out); break;
            case OpKind::Relu: r = ref::relu_into(view(node.a), out); break;
            case OpKind::MatMul: r = ref::matmul_into(view(node.a), view(node.b), out); break;
            case OpKind::Transpose: r = ref::transpose_into(view(node.a), out); break;
            case OpKind::Input: break;  // handled above
        }
        if (!r) {
            return fail(from(r.error()));  // unreachable: shapes were checked when the node was added
        }
        (*slots)[i] = Slot{.data = storage->data(), .size = storage->size()};
    }
    return view(output.index);
}

}  // namespace aios::nn

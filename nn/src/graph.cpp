#include "aios/nn/graph.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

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

bool binary(OpKind op) noexcept {
    return op == OpKind::Add || op == OpKind::Mul || op == OpKind::MatMul;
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

std::size_t Graph::scratch_bytes(std::size_t count) const noexcept {
    std::size_t total = rounded_bytes(nodes_.size(), sizeof(Slot));
    total = saturating_add(total, rounded_bytes(count, sizeof(std::uint32_t)));
    total = saturating_add(total, rounded_bytes(count, sizeof(std::size_t)));
    return saturating_add(total, rounded_bytes(count, sizeof(Block)));
}

std::size_t Graph::arena_bytes() const noexcept {
    // A plan never needs more floats than one buffer per computed node.
    std::size_t floats = 0;
    for (const Node& node : nodes_) {
        if (node.op != OpKind::Input) {
            floats = saturating_add(floats, node.shape.numel());
        }
    }
    return saturating_add(scratch_bytes(nodes_.size()), rounded_bytes(floats, sizeof(float)));
}

std::expected<std::size_t, GraphError> Graph::arena_bytes(NodeId output) const {
    if (!known(output)) {
        return std::unexpected(GraphError::UnknownNode);
    }
    const std::size_t count = std::size_t{output.index} + 1;
    std::vector<std::uint32_t> last_use(count);
    std::vector<std::size_t> offset(count);
    std::vector<Block> free(count);
    const std::size_t floats = plan(output.index, last_use, offset, free);
    return saturating_add(scratch_bytes(count), rounded_bytes(floats, sizeof(float)));
}

std::size_t Graph::plan(std::uint32_t output, std::span<std::uint32_t> last_use, std::span<std::size_t> offset,
                        std::span<Block> free) const noexcept {
    for (std::uint32_t i = 0; i <= output; ++i) {
        last_use[i] = i;
        const Node& node = nodes_[i];
        if (node.op != OpKind::Input) {
            last_use[node.a] = i;
            if (binary(node.op)) {
                last_use[node.b] = i;
            }
        }
    }
    last_use[output] = std::numeric_limits<std::uint32_t>::max();  // the result outlives execute()

    std::size_t blocks = 0;  // free[0, blocks) is sorted by offset, with no two ranges touching
    std::size_t end = 0;
    const auto release = [&](std::size_t at, std::size_t size) {
        std::size_t k = 0;
        while (k < blocks && free[k].offset < at) {
            ++k;
        }
        const bool joins_prev = k > 0 && free[k - 1].offset + free[k - 1].size == at;
        const bool joins_next = k < blocks && at + size == free[k].offset;
        if (joins_prev && joins_next) {
            free[k - 1].size += size + free[k].size;
            std::copy(free.begin() + static_cast<std::ptrdiff_t>(k + 1),
                      free.begin() + static_cast<std::ptrdiff_t>(blocks),
                      free.begin() + static_cast<std::ptrdiff_t>(k));
            --blocks;
        } else if (joins_prev) {
            free[k - 1].size += size;
        } else if (joins_next) {
            free[k] = Block{.offset = at, .size = size + free[k].size};
        } else {
            std::copy_backward(free.begin() + static_cast<std::ptrdiff_t>(k),
                               free.begin() + static_cast<std::ptrdiff_t>(blocks),
                               free.begin() + static_cast<std::ptrdiff_t>(blocks + 1));
            free[k] = Block{.offset = at, .size = size};
            ++blocks;
        }
    };

    for (std::uint32_t i = 0; i <= output; ++i) {
        const Node& node = nodes_[i];
        if (node.op == OpKind::Input) {
            continue;
        }
        const std::size_t need = node.shape.numel();
        std::size_t k = 0;
        while (k < blocks && free[k].size < need) {
            ++k;
        }
        if (k < blocks) {  // first fit
            offset[i] = free[k].offset;
            free[k].offset += need;
            free[k].size -= need;
            if (free[k].size == 0) {
                std::copy(free.begin() + static_cast<std::ptrdiff_t>(k + 1),
                          free.begin() + static_cast<std::ptrdiff_t>(blocks),
                          free.begin() + static_cast<std::ptrdiff_t>(k));
                --blocks;
            }
        } else {
            offset[i] = end;
            end = saturating_add(end, need);
        }
        // Operands whose last reader was this node: their buffers serve later nodes.
        const std::uint32_t a = node.a;
        if (nodes_[a].op != OpKind::Input && last_use[a] == i) {
            release(offset[a], nodes_[a].shape.numel());
        }
        const std::uint32_t b = node.b;
        if (binary(node.op) && b != a && nodes_[b].op != OpKind::Input && last_use[b] == i) {
            release(offset[b], nodes_[b].shape.numel());
        }
    }
    return end;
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
    const std::size_t count = std::size_t{output.index} + 1;
    auto last_use = arena.allocate<std::uint32_t>(count);
    auto offset = arena.allocate<std::size_t>(count);
    auto free = arena.allocate<Block>(count);
    if (!slots || !last_use || !offset || !free) {
        return fail(GraphError::OutOfMemory);
    }
    auto block = arena.allocate<float>(plan(output.index, *last_use, *offset, *free));
    if (!block) {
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
        const std::span<float> storage = block->subspan((*offset)[i], node.shape.numel());
        const TensorView out{.shape = node.shape, .data = storage};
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
        (*slots)[i] = Slot{.data = storage.data(), .size = storage.size()};
    }
    return view(output.index);
}

}  // namespace aios::nn

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "aios/nn/arena.hpp"
#include "aios/nn/tensor.hpp"

/// Static compute graph (roadmap M5.13). Nodes are appended one at a time and may only use nodes that
/// already exist, so the graph is a DAG by construction and creation order is a topological order.
/// Shapes are inferred and checked when a node is added. execute() runs every node in creation
/// order with the scalar reference kernels, writing into an Arena: the order is fixed, so results are
/// bit-identical run to run, and execution makes no heap allocation.
/// TODO(roadmap M5.13): buffer reuse (liveness planning), and dispatching nodes to accelerated backends.
namespace aios::nn {

enum class GraphError : std::uint8_t {
    UnknownNode,    ///< a node id that this graph did not hand out
    ShapeMismatch,  ///< operand shapes do not fit the op, or the result's element count overflows
    RankMismatch,   ///< the op needs a different number of axes
    BadInputs,      ///< execute() got the wrong number of inputs, or one has the wrong shape or size
    OutOfMemory,    ///< the arena cannot hold the activations (see arena_bytes())
};

struct NodeId {
    std::uint32_t index{0};
    constexpr bool operator==(const NodeId&) const = default;
};

enum class OpKind : std::uint8_t { Input, Add, Mul, Scale, Relu, MatMul, Transpose };

class Graph {
public:
    /// A graph input, bound by position (the order of input() calls) when the graph runs.
    NodeId input(Shape shape);

    [[nodiscard]] std::expected<NodeId, GraphError> add(NodeId a, NodeId b);
    [[nodiscard]] std::expected<NodeId, GraphError> mul(NodeId a, NodeId b);
    [[nodiscard]] std::expected<NodeId, GraphError> scale(NodeId a, float s);
    [[nodiscard]] std::expected<NodeId, GraphError> relu(NodeId a);
    [[nodiscard]] std::expected<NodeId, GraphError> matmul(NodeId a, NodeId b);
    [[nodiscard]] std::expected<NodeId, GraphError> transpose(NodeId a);

    [[nodiscard]] std::size_t size() const noexcept { return nodes_.size(); }
    [[nodiscard]] std::size_t input_count() const noexcept { return input_count_; }
    [[nodiscard]] std::expected<Shape, GraphError> shape(NodeId n) const;
    [[nodiscard]] std::expected<OpKind, GraphError> kind(NodeId n) const;

    /// Arena bytes one execute() needs for any output, alignment included: an upper bound of every
    /// arena_bytes(output), so an arena with this much free always runs.
    [[nodiscard]] std::size_t arena_bytes() const noexcept;
    /// Exact arena bytes execute(..., output) uses, after liveness planning.
    [[nodiscard]] std::expected<std::size_t, GraphError> arena_bytes(NodeId output) const;

    /// Runs nodes in creation order up to and including `output` (later nodes are skipped; every input
    /// is still checked) and returns `output`'s value. A computed value lives in `arena` until the
    /// caller releases it. If `output` is an input node, the result aliases that caller-supplied input
    /// and lives only as long as it. On any error the arena is rolled back to where it was.
    [[nodiscard]] std::expected<ConstTensorView, GraphError> execute(Arena& arena,
                                                                     std::span<const ConstTensorView> inputs,
                                                                     NodeId output) const;

private:
    struct Node {
        OpKind op{OpKind::Input};
        std::uint32_t a{0};
        std::uint32_t b{0};
        float scalar{0.0F};
        Shape shape;
    };

    /// A free range of the planned activation block, in floats.
    struct Block {
        std::size_t offset;
        std::size_t size;
    };

    [[nodiscard]] bool known(NodeId n) const noexcept { return n.index < nodes_.size(); }
    /// Plans nodes [0, output] into one block: offset[i] for each computed node, returning the block's
    /// size in floats. The spans hold output + 1 entries each; nothing is allocated.
    [[nodiscard]] std::size_t plan(std::uint32_t output, std::span<std::uint32_t> last_use,
                                   std::span<std::size_t> offset, std::span<Block> free) const noexcept;
    /// Arena bytes of the planning scratch and slot table for outputs up to index `count - 1`.
    [[nodiscard]] std::size_t scratch_bytes(std::size_t count) const noexcept;
    NodeId push(Node node);

    std::vector<Node> nodes_;
    std::size_t input_count_{0};
};

}  // namespace aios::nn

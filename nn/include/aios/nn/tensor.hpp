#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <initializer_list>
#include <span>
#include <vector>

namespace aios::nn {

/// Why a tensor operation refused its inputs. Expected failures, so they travel in std::expected.
enum class TensorError : unsigned char {
    ShapeMismatch,  ///< element counts or dimensions do not line up
    RankMismatch,   ///< the operation needs a different number of axes
};

/// Dimensions of a dense tensor, outermost first. Rank 0 is a scalar.
class Shape {
public:
    static constexpr std::size_t kMaxRank = 4;

    constexpr Shape() = default;
    constexpr Shape(std::initializer_list<std::size_t> dims) {
        // TODO(roadmap M5.2): report rank overflow instead of truncating once Shape is built from untrusted input.
        for (const std::size_t d : dims) {
            if (rank_ == kMaxRank) break;
            dims_.at(rank_++) = d;
        }
    }

    [[nodiscard]] constexpr std::size_t rank() const noexcept { return rank_; }
    [[nodiscard]] constexpr std::size_t operator[](std::size_t axis) const { return dims_.at(axis); }
    [[nodiscard]] constexpr std::size_t numel() const noexcept {
        std::size_t n = 1;
        for (std::size_t i = 0; i < rank_; ++i) n *= dims_.at(i);
        return n;
    }

    constexpr bool operator==(const Shape&) const = default;

private:
    std::array<std::size_t, kMaxRank> dims_{};
    std::size_t rank_{0};
};

/// Dense, row-major, owning float32 tensor. The scalar reference backend defines its numerics;
/// every accelerated backend must reproduce the reference bit for bit.
// TODO(roadmap M5.2): storage moves to an arena allocator so the engine can run freestanding.
class Tensor {
public:
    explicit Tensor(Shape shape) : shape_(shape), data_(shape.numel(), 0.0F) {}

    /// Builds a tensor from values in row-major order; refuses a count that does not match the shape.
    [[nodiscard]] static std::expected<Tensor, TensorError> from(Shape shape, std::initializer_list<float> values) {
        return from(shape, std::span<const float>(values.begin(), values.size()));
    }
    [[nodiscard]] static std::expected<Tensor, TensorError> from(Shape shape, std::span<const float> values) {
        if (values.size() != shape.numel()) return std::unexpected(TensorError::ShapeMismatch);
        Tensor t(shape);
        for (std::size_t i = 0; i < values.size(); ++i) t.data_[i] = values[i];
        return t;
    }

    [[nodiscard]] const Shape& shape() const noexcept { return shape_; }
    [[nodiscard]] std::size_t numel() const noexcept { return data_.size(); }
    [[nodiscard]] std::span<float> data() noexcept { return data_; }
    [[nodiscard]] std::span<const float> data() const noexcept { return data_; }

    /// Element (row, col) of a rank-2 tensor.
    [[nodiscard]] float& at(std::size_t row, std::size_t col) { return data_.at((row * shape_[1]) + col); }
    [[nodiscard]] float at(std::size_t row, std::size_t col) const { return data_.at((row * shape_[1]) + col); }

private:
    Shape shape_;
    std::vector<float> data_;
};

/// True when both tensors have the same shape and identical bit patterns, the equality replay needs.
/// Unlike ==, a NaN equals the same NaN, and -0 differs from +0.
[[nodiscard]] bool bit_equal(const Tensor& a, const Tensor& b) noexcept;

}  // namespace aios::nn

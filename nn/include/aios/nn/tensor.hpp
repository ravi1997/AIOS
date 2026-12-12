#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace aios::nn {

/// Why a tensor operation refused its inputs. Expected failures, so they travel in std::expected.
enum class TensorError : unsigned char {
    ShapeMismatch,  ///< element counts or dimensions do not line up
    RankMismatch,   ///< the operation needs a different number of axes
    Overlap,        ///< an output's storage overlaps an input in a way the kernel cannot handle
};

/// Dimensions of a dense tensor, outermost first. Rank 0 is a scalar.
class Shape {
public:
    static constexpr std::size_t kMaxRank = 4;

    constexpr Shape() = default;
    /// Throws std::length_error for more than kMaxRank dimensions or an element count that overflows
    /// size_t: both are caller bugs, never silently truncated or wrapped.
    constexpr Shape(std::initializer_list<std::size_t> dims) {
        if (dims.size() > kMaxRank) {
            throw std::length_error("aios::nn::Shape: rank above kMaxRank");
        }
        std::size_t n = 1;
        for (const std::size_t d : dims) {
            if (d != 0 && n > std::numeric_limits<std::size_t>::max() / d) {
                throw std::length_error("aios::nn::Shape: element count overflows");
            }
            n *= d;
            dims_.at(rank_++) = d;
        }
        numel_ = n;
    }

    [[nodiscard]] constexpr std::size_t rank() const noexcept { return rank_; }
    [[nodiscard]] constexpr std::size_t operator[](std::size_t axis) const { return dims_.at(axis); }
    [[nodiscard]] constexpr std::size_t numel() const noexcept { return numel_; }

    constexpr bool operator==(const Shape&) const = default;

private:
    std::array<std::size_t, kMaxRank> dims_{};
    std::size_t rank_{0};
    std::size_t numel_{1};
};

/// Dense, row-major, owning float32 tensor. The scalar reference backend defines its numerics;
/// every accelerated backend must reproduce the reference bit for bit.
// TODO(roadmap M5.12): storage moves to an arena allocator so the engine can run freestanding.
class Tensor {
public:
    explicit Tensor(Shape shape) : shape_(shape), data_(shape.numel(), 0.0F) {}

    // Shape and storage always agree: a moved-from tensor becomes empty ([0]), and copy assignment
    // builds the copy before touching either member.
    Tensor(const Tensor&) = default;
    Tensor(Tensor&& other) noexcept : shape_(std::exchange(other.shape_, Shape{0})), data_(std::move(other.data_)) {
        other.data_.clear();
    }
    Tensor& operator=(const Tensor& other) {
        if (this != &other) {
            Tensor copy(other);
            *this = std::move(copy);
        }
        return *this;
    }
    Tensor& operator=(Tensor&& other) noexcept {
        if (this != &other) {
            shape_ = std::exchange(other.shape_, Shape{0});
            data_ = std::move(other.data_);
            other.data_.clear();
        }
        return *this;
    }
    ~Tensor() = default;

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

    /// Element (row, col) of a rank-2 tensor. Throws std::out_of_range unless the tensor is rank 2 and
    /// both coordinates are inside it.
    [[nodiscard]] float& at(std::size_t row, std::size_t col) { return data_[offset(row, col)]; }
    [[nodiscard]] float at(std::size_t row, std::size_t col) const { return data_[offset(row, col)]; }

private:
    [[nodiscard]] std::size_t offset(std::size_t row, std::size_t col) const {
        if (shape_.rank() != 2 || row >= shape_[0] || col >= shape_[1]) {
            throw std::out_of_range("aios::nn::Tensor::at: coordinate outside the tensor");
        }
        return (row * shape_[1]) + col;
    }

    Shape shape_;
    std::vector<float> data_;
};

/// True when both tensors have the same shape and identical bit patterns, the equality replay needs.
/// Unlike ==, a NaN equals the same NaN, and -0 differs from +0.
[[nodiscard]] bool bit_equal(const Tensor& a, const Tensor& b) noexcept;

}  // namespace aios::nn

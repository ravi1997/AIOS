#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>

#include "aios/nn/tensor.hpp"

/// Arena allocator for tensor storage (roadmap M5.12a). Bump allocation from one caller-owned buffer:
/// no heap, no free list, O(1) allocate and roll back, so numeric kernels can run with a fixed memory
/// budget and the engine can later build freestanding. Header-only on purpose.
/// The reference kernels have `_into` forms that write into these views (see reference_ops.hpp).
namespace aios::nn {

enum class ArenaError : std::uint8_t {
    OutOfMemory,  ///< the request (rounded up to kAlignment) does not fit in what is left
};

class Arena {
public:
    /// Every allocation starts on a 64-byte boundary (a cache line; enough for AVX-512 loads).
    static constexpr std::size_t kAlignment = 64;

    /// A point to roll back to: the number of bytes in use when it was taken.
    struct Mark {
        std::size_t used{0};
    };

    /// Uses the part of `buffer` that starts at its first kAlignment boundary. The arena does not own it.
    explicit Arena(std::span<std::byte> buffer) noexcept {
        const auto addr = reinterpret_cast<std::uintptr_t>(buffer.data());
        const std::size_t skip = (kAlignment - (addr % kAlignment)) % kAlignment;
        if (skip <= buffer.size()) {
            base_ = buffer.data() + skip;
            capacity_ = buffer.size() - skip;
        }
    }

    /// n value-initialised (zeroed) objects of an implicit-lifetime, trivially destructible type.
    template <typename T>
    [[nodiscard]] std::expected<std::span<T>, ArenaError> allocate(std::size_t n) {
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>,
                      "arena memory is released without running destructors");
        static_assert(std::is_trivially_default_constructible_v<T>,
                      "value-initialisation must be zero-initialisation: no user code, no heap, no throw");
        static_assert(alignof(T) <= kAlignment);
        const std::size_t left = capacity_ - used_;
        if (n > left / sizeof(T)) {
            return std::unexpected(ArenaError::OutOfMemory);
        }
        const std::size_t bytes = n * sizeof(T);
        const std::size_t rounded = bytes + ((kAlignment - (bytes % kAlignment)) % kAlignment);
        if (rounded > left) {
            return std::unexpected(ArenaError::OutOfMemory);
        }
        T* first = std::uninitialized_value_construct_n(reinterpret_cast<T*>(base_ + used_), n) - n;
        used_ += rounded;
        high_water_ = used_ > high_water_ ? used_ : high_water_;
        return std::span<T>(first, n);
    }

    [[nodiscard]] Mark mark() const noexcept { return Mark{used_}; }

    /// Frees everything allocated after `m`. Throws std::invalid_argument for a mark ahead of used() or
    /// one not on a kAlignment boundary (which no mark() returns), so alignment can never be lost.
    void release(Mark m) {
        if (m.used > used_ || m.used % kAlignment != 0) {
            throw std::invalid_argument("aios::nn::Arena::release: not a mark of this arena");
        }
        used_ = m.used;
    }

    void reset() noexcept { used_ = 0; }

    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t used() const noexcept { return used_; }
    /// The largest used() ever reached: the budget a workload actually needs.
    [[nodiscard]] std::size_t high_water() const noexcept { return high_water_; }

private:
    std::byte* base_{nullptr};
    std::size_t capacity_{0};
    std::size_t used_{0};
    std::size_t high_water_{0};
};

/// A non-owning row-major float tensor whose storage lives in an Arena.
/// Read-only counterpart of TensorView, for kernel inputs.
struct ConstTensorView {
    Shape shape;
    std::span<const float> data;
};

struct TensorView {
    Shape shape;
    std::span<float> data;

    /// A writable view can always be read, so it converts to a kernel input implicitly.
    // NOLINTNEXTLINE(google-explicit-constructor,hicpp-explicit-conversions)
    operator ConstTensorView() const noexcept { return {.shape = shape, .data = data}; }

    /// Element (row, col) of a rank-2 view. Throws std::out_of_range outside the view or when the shape
    /// and the storage disagree in size.
    [[nodiscard]] float& at(std::size_t row, std::size_t col) const {
        if (shape.rank() != 2 || data.size() != shape.numel() || row >= shape[0] || col >= shape[1]) {
            throw std::out_of_range("aios::nn::TensorView::at: coordinate outside the view");
        }
        return data[(row * shape[1]) + col];
    }
};

[[nodiscard]] inline ConstTensorView to_const(const TensorView& v) noexcept {
    return v;
}
[[nodiscard]] inline TensorView view_of(Tensor& t) noexcept {
    return {.shape = t.shape(), .data = t.data()};
}
[[nodiscard]] inline ConstTensorView view_of(const Tensor& t) noexcept {
    return {.shape = t.shape(), .data = t.data()};
}

/// A zeroed view of `shape` carved from `arena`.
[[nodiscard]] inline std::expected<TensorView, ArenaError> make_view(Arena& arena, Shape shape) {
    auto storage = arena.allocate<float>(shape.numel());
    if (!storage) {
        return std::unexpected(storage.error());
    }
    return TensorView{.shape = shape, .data = *storage};
}

}  // namespace aios::nn

#include "aios/nn/reference_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <span>
#include <vector>

#include "aios/nn/reduce.hpp"

namespace aios::nn::ref {
namespace {

bool well_formed(const ConstTensorView& v) noexcept {
    return v.data.size() == v.shape.numel();
}

/// True when the two ranges share at least one element. std::less gives a total order on pointers
/// into unrelated arrays, where the built-in < does not.
bool overlaps(std::span<const float> x, std::span<const float> y) noexcept {
    if (x.empty() || y.empty()) {
        return false;
    }
    const std::less<> lt;
    return lt(x.data(), y.data() + y.size()) && lt(y.data(), x.data() + x.size());
}

/// Elementwise kernels read element i before writing element i, so only exact aliasing is safe.
bool bad_alias(std::span<const float> in, std::span<const float> out) noexcept {
    return overlaps(in, out) && in.data() != out.data();
}

template <typename F>
std::expected<void, TensorError> zip_into(ConstTensorView a, ConstTensorView b, TensorView out, F f) {
    const ConstTensorView o = to_const(out);
    if (a.shape != b.shape || out.shape != a.shape || !well_formed(a) || !well_formed(b) || !well_formed(o)) {
        return std::unexpected(TensorError::ShapeMismatch);
    }
    if (bad_alias(a.data, o.data) || bad_alias(b.data, o.data)) {
        return std::unexpected(TensorError::Overlap);
    }
    for (std::size_t i = 0; i < out.data.size(); ++i) {
        out.data[i] = f(a.data[i], b.data[i]);
    }
    return {};
}

template <typename F>
std::expected<void, TensorError> map_into(ConstTensorView a, TensorView out, F f) {
    const ConstTensorView o = to_const(out);
    if (out.shape != a.shape || !well_formed(a) || !well_formed(o)) {
        return std::unexpected(TensorError::ShapeMismatch);
    }
    if (bad_alias(a.data, o.data)) {
        return std::unexpected(TensorError::Overlap);
    }
    for (std::size_t i = 0; i < out.data.size(); ++i) {
        out.data[i] = f(a.data[i]);
    }
    return {};
}

/// Runs an `_into` kernel on a fresh Tensor of `shape`, so both forms share one implementation.
template <typename K>
std::expected<Tensor, TensorError> into_new(Shape shape, K kernel) {
    Tensor out(shape);
    if (auto r = kernel(view_of(out)); !r) {
        return std::unexpected(r.error());
    }
    return out;
}

}  // namespace

std::expected<void, TensorError> add_into(ConstTensorView a, ConstTensorView b, TensorView out) {
    return zip_into(a, b, out, [](float x, float y) { return canonical_nan(x + y); });
}

std::expected<void, TensorError> mul_into(ConstTensorView a, ConstTensorView b, TensorView out) {
    return zip_into(a, b, out, [](float x, float y) { return canonical_nan(x * y); });
}

std::expected<void, TensorError> scale_into(ConstTensorView a, float s, TensorView out) {
    return map_into(a, out, [s](float x) { return canonical_nan(x * s); });
}

std::expected<void, TensorError> relu_into(ConstTensorView a, TensorView out) {
    return map_into(a, out, [](float x) { return x > 0.0F ? x : 0.0F; });
}

std::expected<void, TensorError> matmul_into(ConstTensorView a, ConstTensorView b, TensorView out) {
    if (a.shape.rank() != 2 || b.shape.rank() != 2 || out.shape.rank() != 2) {
        return std::unexpected(TensorError::RankMismatch);
    }
    const std::size_t m = a.shape[0];
    const std::size_t k = a.shape[1];
    const std::size_t n = b.shape[1];
    const ConstTensorView o = to_const(out);
    if (b.shape[0] != k || out.shape[0] != m || out.shape[1] != n || !well_formed(a) || !well_formed(b) ||
        !well_formed(o)) {
        return std::unexpected(TensorError::ShapeMismatch);
    }
    if (overlaps(a.data, o.data) || overlaps(b.data, o.data)) {
        return std::unexpected(TensorError::Overlap);
    }
    if (out.data.empty() || k == 0) {
        for (float& z : out.data) {
            z = 0.0F;  // every dot is the empty sum +0
        }
        return {};
    }
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            out.data[(i * n) + j] = dot_strided(&a.data[i * k], 1, &b.data[j], n, k);
        }
    }
    return {};
}

std::expected<void, TensorError> transpose_into(ConstTensorView a, TensorView out) {
    if (a.shape.rank() != 2 || out.shape.rank() != 2) {
        return std::unexpected(TensorError::RankMismatch);
    }
    const std::size_t m = a.shape[0];
    const std::size_t n = a.shape[1];
    const ConstTensorView o = to_const(out);
    if (out.shape[0] != n || out.shape[1] != m || !well_formed(a) || !well_formed(o)) {
        return std::unexpected(TensorError::ShapeMismatch);
    }
    if (overlaps(a.data, o.data)) {
        return std::unexpected(TensorError::Overlap);
    }
    if (out.data.empty()) {
        return {};  // m or n is 0; skip the loops, which could still run m empty rows
    }
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            out.data[(j * m) + i] = a.data[(i * n) + j];
        }
    }
    return {};
}

std::expected<Tensor, TensorError> add(const Tensor& a, const Tensor& b) {
    if (a.shape() != b.shape()) {
        return std::unexpected(TensorError::ShapeMismatch);  // before allocating the output
    }
    return into_new(a.shape(), [&](TensorView out) { return add_into(view_of(a), view_of(b), out); });
}

std::expected<Tensor, TensorError> mul(const Tensor& a, const Tensor& b) {
    if (a.shape() != b.shape()) {
        return std::unexpected(TensorError::ShapeMismatch);  // before allocating the output
    }
    return into_new(a.shape(), [&](TensorView out) { return mul_into(view_of(a), view_of(b), out); });
}

Tensor scale(const Tensor& a, float s) {
    return *into_new(a.shape(), [&](TensorView out) { return scale_into(view_of(a), s, out); });
}

Tensor relu(const Tensor& a) {
    return *into_new(a.shape(), [&](TensorView out) { return relu_into(view_of(a), out); });
}

std::expected<Tensor, TensorError> matmul(const Tensor& a, const Tensor& b) {
    if (a.shape().rank() != 2 || b.shape().rank() != 2) {
        return std::unexpected(TensorError::RankMismatch);
    }
    if (b.shape()[0] != a.shape()[1]) {
        return std::unexpected(TensorError::ShapeMismatch);
    }
    return into_new(Shape{a.shape()[0], b.shape()[1]},
                    [&](TensorView out) { return matmul_into(view_of(a), view_of(b), out); });
}

std::expected<Tensor, TensorError> sparse_matmul(const Tensor& a, const Tensor& b) {
    if (a.shape().rank() != 2 || b.shape().rank() != 2) {
        return std::unexpected(TensorError::RankMismatch);
    }
    const std::size_t m = a.shape()[0];
    const std::size_t k = a.shape()[1];
    const std::size_t n = b.shape()[1];
    if (b.shape()[0] != k) {
        return std::unexpected(TensorError::ShapeMismatch);
    }
    Tensor out(Shape{m, n});  // starts at +0: the empty sum
    if (out.numel() == 0 || k == 0) {
        return out;  // nothing to add, and b may hold no element to index (as in matmul_into)
    }
    const auto av = a.data();
    const auto bv = b.data();
    const auto ov = out.data();
    // lanes[j * kReduceLanes + l] is lane l of output column j inside the current block.
    std::vector<float> lanes(n * kReduceLanes, 0.0F);
    const auto fold_into = [&](std::span<float> row) {
        for (std::size_t j = 0; j < n; ++j) {
            float* lane = &lanes[j * kReduceLanes];
            for (std::size_t h = kReduceLanes / 2; h > 0; h /= 2) {
                for (std::size_t l = 0; l < h; ++l) {
                    lane[l] = lane[l] + lane[l + h];
                }
            }
            row[j] = row[j] + lane[0];
            std::fill_n(lane, kReduceLanes, 0.0F);
        }
    };
    for (std::size_t i = 0; i < m; ++i) {
        const auto row = ov.subspan(i * n, n);
        bool open = false;  // the current block holds at least one kept term
        std::size_t block = 0;
        for (std::size_t p = 0; p < k; ++p) {
            const float x = av[(i * k) + p];
            if (x == 0.0F) {
                continue;  // +-0 times a finite weight is +-0, which leaves a lane unchanged
            }
            if (open && p / kReduceBlock != block) {
                fold_into(row);  // block partials go in ascending block order; empty blocks add +0
            }
            block = p / kReduceBlock;
            open = true;
            const std::size_t l = (p % kReduceBlock) % kReduceLanes;
            const float* w = &bv[p * n];
            for (std::size_t j = 0; j < n; ++j) {
                const float prod = x * w[j];
                lanes[(j * kReduceLanes) + l] = lanes[(j * kReduceLanes) + l] + prod;
            }
        }
        if (open) {
            fold_into(row);
        }
        for (float& z : row) {
            z = canonical_nan(z);
        }
    }
    return out;
}

bool all_finite(const Tensor& a) noexcept {
    return std::ranges::all_of(a.data(), [](float v) { return std::isfinite(v); });
}

float sum(const Tensor& a) noexcept {
    return sum(a.data());
}

std::expected<Tensor, TensorError> transpose(const Tensor& a) {
    if (a.shape().rank() != 2) {
        return std::unexpected(TensorError::RankMismatch);
    }
    return into_new(Shape{a.shape()[1], a.shape()[0]}, [&](TensorView out) { return transpose_into(view_of(a), out); });
}

}  // namespace aios::nn::ref

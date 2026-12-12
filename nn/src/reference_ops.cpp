#include "aios/nn/reference_ops.hpp"

#include <cstddef>

namespace aios::nn::ref {
namespace {

template <typename F>
std::expected<Tensor, TensorError> zip(const Tensor& a, const Tensor& b, F f) {
    if (a.shape() != b.shape()) {
        return std::unexpected(TensorError::ShapeMismatch);
    }
    Tensor out(a.shape());
    const auto x = a.data();
    const auto y = b.data();
    const auto z = out.data();
    for (std::size_t i = 0; i < z.size(); ++i) {
        z[i] = f(x[i], y[i]);
    }
    return out;
}

template <typename F>
Tensor map(const Tensor& a, F f) {
    Tensor out(a.shape());
    const auto x = a.data();
    const auto z = out.data();
    for (std::size_t i = 0; i < z.size(); ++i) {
        z[i] = f(x[i]);
    }
    return out;
}

}  // namespace

std::expected<Tensor, TensorError> add(const Tensor& a, const Tensor& b) {
    return zip(a, b, [](float x, float y) { return x + y; });
}

std::expected<Tensor, TensorError> mul(const Tensor& a, const Tensor& b) {
    return zip(a, b, [](float x, float y) { return x * y; });
}

Tensor scale(const Tensor& a, float s) {
    return map(a, [s](float x) { return x * s; });
}

Tensor relu(const Tensor& a) {
    return map(a, [](float x) { return x > 0.0F ? x : 0.0F; });
}

std::expected<Tensor, TensorError> matmul(const Tensor& a, const Tensor& b) {
    if (a.shape().rank() != 2 || b.shape().rank() != 2) {
        return std::unexpected(TensorError::RankMismatch);
    }
    const std::size_t m = a.shape()[0];
    const std::size_t k = a.shape()[1];
    const std::size_t n = b.shape()[1];
    if (b.shape()[0] != k) {
        return std::unexpected(TensorError::ShapeMismatch);
    }
    Tensor c(Shape{m, n});
    if (c.numel() == 0 || k == 0) {
        return c;  // empty, or every dot is the empty sum +0
    }
    const auto x = a.data();
    const auto y = b.data();
    const auto z = c.data();
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            float acc = 0.0F;
            for (std::size_t p = 0; p < k; ++p) {
                const float prod = x[(i * k) + p] * y[(p * n) + j];
                acc = acc + prod;
            }
            z[(i * n) + j] = acc;
        }
    }
    return c;
}

float sum(const Tensor& a) noexcept {
    float acc = 0.0F;
    for (const float v : a.data()) {
        acc = acc + v;
    }
    return acc;
}

std::expected<Tensor, TensorError> transpose(const Tensor& a) {
    if (a.shape().rank() != 2) {
        return std::unexpected(TensorError::RankMismatch);
    }
    const std::size_t m = a.shape()[0];
    const std::size_t n = a.shape()[1];
    Tensor t(Shape{n, m});
    if (t.numel() == 0) {
        return t;
    }
    const auto x = a.data();
    const auto z = t.data();
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            z[(j * m) + i] = x[(i * n) + j];
        }
    }
    return t;
}

}  // namespace aios::nn::ref

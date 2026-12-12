#include "aios/nn/avx2_ops.hpp"

#include <cstddef>
#include <stdexcept>

#include "aios/nn/reduce.hpp"
#include "aios/nn/reference_ops.hpp"

#ifdef AIOS_NN_HAVE_AVX2
#include "avx2_kernels.hpp"
#endif

namespace aios::nn::avx2 {

#ifdef AIOS_NN_HAVE_AVX2

static_assert(kReduceLanes == 16, "the AVX2 kernels hold 16 lanes in two 8-wide registers");

bool available() noexcept {
    // GCC returns int and Clang returns bool, so let the return convert.
    return __builtin_cpu_supports("avx2");
}

float sum(std::span<const float> x) noexcept {
    return available() ? canonical_nan(kernels::sum(x.data(), x.size(), kReduceBlock)) : ref::sum(x);
}

float dot(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("aios::nn::avx2::dot: length mismatch");
    }
    return available() ? canonical_nan(kernels::dot(a.data(), b.data(), a.size(), kReduceBlock)) : ref::dot(a, b);
}

std::expected<Tensor, TensorError> matmul(const Tensor& a, const Tensor& b) {
    if (!available()) {
        return ref::matmul(a, b);
    }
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
        return c;  // zeros, as ref::matmul; never form pointers into empty storage
    }
    const float* x = a.data().data();
    const float* y = b.data().data();
    float* z = c.data().data();
    for (std::size_t i = 0; i < m; ++i) {
        std::size_t j = 0;
        for (; j + 8 <= n; j += 8) {
            float* out = z + (i * n) + j;
            kernels::matmul_row8(x + (i * k), y, k, n, j, out, kReduceBlock);
            for (std::size_t c8 = 0; c8 < 8; ++c8) {
                out[c8] = canonical_nan(out[c8]);
            }
        }
        for (; j < n; ++j) {
            z[(i * n) + j] = ref::dot_strided(x + (i * k), 1, y + j, n, k);
        }
    }
    return c;
}

#else  // no AVX2 kernels in this build: the reference stands in.

bool available() noexcept {
    return false;
}
float sum(std::span<const float> x) noexcept {
    return ref::sum(x);
}
float dot(std::span<const float> a, std::span<const float> b) {
    return ref::dot(a, b);
}
std::expected<Tensor, TensorError> matmul(const Tensor& a, const Tensor& b) {
    return ref::matmul(a, b);
}

#endif

}  // namespace aios::nn::avx2

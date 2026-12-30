#include "aios/nn/avx2_ops.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "aios/nn/attention.hpp"
#include "aios/nn/gguf.hpp"
#include "aios/nn/math.hpp"
#include "aios/nn/reduce.hpp"
#include "aios/nn/reference_ops.hpp"

#ifdef AIOS_NN_HAVE_AVX2
#include "avx2_kernels.hpp"
#endif

namespace aios::nn::avx2 {

namespace {
std::atomic<int>& force_reference_count() noexcept {
    static std::atomic<int> count{0};
    return count;
}
std::atomic<std::uint64_t>& matmul_kernel_count() noexcept {
    static std::atomic<std::uint64_t> count{0};
    return count;
}
}  // namespace

std::uint64_t matmul_kernel_calls() noexcept {
    return matmul_kernel_count().load();
}

ForceReference::ForceReference() noexcept {
    force_reference_count().fetch_add(1);
}
ForceReference::~ForceReference() {
    force_reference_count().fetch_sub(1);
}

#ifdef AIOS_NN_HAVE_AVX2

static_assert(kReduceLanes == 16, "the AVX2 kernels hold 16 lanes in two 8-wide registers");

namespace {

void require(bool ok, const char* what) {
    if (!ok) {
        throw std::invalid_argument(what);
    }
}

}  // namespace

bool available() noexcept {
    // GCC returns int and Clang returns bool, so let the return convert.
    return force_reference_count().load() == 0 && __builtin_cpu_supports("avx2");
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
    if (n >= 8) {
        matmul_kernel_count().fetch_add(1);  // at least one matmul_row8 ran
    }
    return c;
}

std::expected<Tensor, TensorError> sparse_matmul(const Tensor& a, const Tensor& b) {
    if (!available()) {
        return ref::sparse_matmul(a, b);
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
    Tensor out(Shape{m, n});
    if (out.numel() == 0 || k == 0) {
        return out;  // zeros, as ref::sparse_matmul; never form pointers into empty storage
    }
    const float* x = a.data().data();
    const float* w = b.data().data();
    // lanes[l * n + j] is lane l of output column j in the current block: lane-major, so one kept row
    // updates n contiguous floats of its lane, eight columns per vector.
    std::vector<float> lanes(kReduceLanes * n, 0.0F);
    float* lane = lanes.data();
    bool ran = false;
    const auto fold_into = [&](float* row) {
        for (std::size_t h = kReduceLanes / 2; h > 0; h /= 2) {
            for (std::size_t l = 0; l < h; ++l) {
                kernels::add_into(lane + (l * n), lane + ((l + h) * n), n);
            }
        }
        kernels::add_into(row, lane, n);
        std::fill(lanes.begin(), lanes.end(), 0.0F);
    };
    for (std::size_t i = 0; i < m; ++i) {
        float* row = out.data().data() + (i * n);
        bool open = false;
        std::size_t block = 0;
        for (std::size_t p = 0; p < k; ++p) {
            const float xv = x[(i * k) + p];
            if (xv == 0.0F) {
                continue;  // +-0 times a finite weight leaves a lane unchanged (see ref::sparse_matmul)
            }
            if (open && p / kReduceBlock != block) {
                fold_into(row);
            }
            block = p / kReduceBlock;
            open = true;
            kernels::axpy(xv, w + (p * n), lane + (((p % kReduceBlock) % kReduceLanes) * n), n);
            ran = true;
        }
        if (open) {
            fold_into(row);
        }
        for (std::size_t j = 0; j < n; ++j) {
            row[j] = canonical_nan(row[j]);
        }
    }
    if (ran && n >= 8) {
        matmul_kernel_count().fetch_add(1);  // the eight-column row kernel ran
    }
    return out;
}

Tensor rms_norm_rows(const Tensor& x, const Tensor& gain, float eps) {
    if (!available()) {
        return ref::rms_norm_rows(x, gain, eps);
    }
    require(x.shape().rank() == 2, "aios::nn::avx2::rms_norm_rows: need [rows, cols]");
    const std::size_t rows = x.shape()[0];
    const std::size_t cols = x.shape()[1];
    require(gain.shape() == Shape{cols}, "aios::nn::avx2::rms_norm_rows: gain must be [cols]");
    Tensor y(x.shape());
    if (y.numel() == 0) {
        return y;
    }
    for (std::size_t r = 0; r < rows; ++r) {
        const float* in = x.data().data() + (r * cols);
        const float mean_sq = canonical_nan(kernels::dot(in, in, cols, kReduceBlock)) / static_cast<float>(cols);
        const float inv = 1.0F / std::sqrt(mean_sq + eps);
        kernels::scale_gain(in, inv, gain.data().data(), y.data().data() + (r * cols), cols);
    }
    return y;
}

std::expected<Tensor, TensorError> q8_matmul(const Tensor& x, const Q8Matrix& w_t) {
    if (!available()) {
        return nn::q8_matmul(x, w_t);
    }
    if (x.shape().rank() != 2) {
        return std::unexpected(TensorError::RankMismatch);
    }
    const std::size_t m = x.shape()[0];
    const std::size_t k = x.shape()[1];
    if (!well_formed(w_t) || w_t.cols != k) {
        return std::unexpected(TensorError::ShapeMismatch);
    }
    const std::size_t n = w_t.rows;
    Tensor out(Shape{m, n});
    if (out.numel() == 0 || k == 0) {
        return out;  // zeros, as the reference; never form pointers into empty storage
    }
    const std::size_t blocks = k / kQ8Block;
    std::vector<float> scales(blocks);
    std::vector<float> row(k);
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t b = 0; b < blocks; ++b) {
            scales[b] = f16_to_f32(w_t.scales[(j * blocks) + b]);
        }
        kernels::dequantize_q8(w_t.values.data() + (j * k), scales.data(), blocks, row.data());
        for (std::size_t i = 0; i < m; ++i) {
            out.data()[(i * n) + j] =
                canonical_nan(kernels::dot(x.data().data() + (i * k), row.data(), k, kReduceBlock));
        }
    }
    return out;
}

std::expected<Tensor, TensorError> q4_matmul(const Tensor& x, const Q4Matrix& w_t) {
    if (!available()) {
        return nn::q4_matmul(x, w_t);
    }
    if (x.shape().rank() != 2) {
        return std::unexpected(TensorError::RankMismatch);
    }
    const std::size_t m = x.shape()[0];
    const std::size_t k = x.shape()[1];
    if (!well_formed(w_t) || w_t.cols != k) {
        return std::unexpected(TensorError::ShapeMismatch);
    }
    const std::size_t n = w_t.rows;
    Tensor out(Shape{m, n});
    if (out.numel() == 0 || k == 0) {
        return out;  // zeros, as the reference; never form pointers into empty storage
    }
    const std::size_t blocks = k / kQ4Block;
    std::vector<float> scales(blocks);
    std::vector<float> row(k);
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t b = 0; b < blocks; ++b) {
            scales[b] = f16_to_f32(w_t.scales[(j * blocks) + b]);
        }
        kernels::dequantize_q4(w_t.quants.data() + (j * k / 2), scales.data(), blocks, row.data());
        for (std::size_t i = 0; i < m; ++i) {
            out.data()[(i * n) + j] =
                canonical_nan(kernels::dot(x.data().data() + (i * k), row.data(), k, kReduceBlock));
        }
    }
    return out;
}

void exp(std::span<const float> x, std::span<float> out) {
    if (x.size() != out.size()) {
        throw std::invalid_argument("aios::nn::avx2::exp: length mismatch");
    }
    if (!available()) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            out[i] = math::exp(x[i]);
        }
        return;
    }
    if (!x.empty()) {
        kernels::exp(x.data(), out.data(), x.size());
    }
}

Tensor softmax_rows(const Tensor& x) {
    if (!available()) {
        return ref::softmax_rows(x);
    }
    require(x.shape().rank() == 2, "aios::nn::avx2::softmax_rows: need [rows, cols]");
    const std::size_t rows = x.shape()[0];
    const std::size_t cols = x.shape()[1];
    Tensor p(x.shape());
    for (std::size_t r = 0; r < rows; ++r) {
        const auto in = x.data().subspan(r * cols, cols);
        const auto out = p.data().subspan(r * cols, cols);
        float m = -std::numeric_limits<float>::infinity();
        for (const float v : in) {
            m = v > m ? v : m;
        }
        if (m == -std::numeric_limits<float>::infinity()) {
            continue;  // fully masked row: all weights stay +0, as in the reference
        }
        for (std::size_t c = 0; c < cols; ++c) {
            out[c] = in[c] - m;
        }
        kernels::exp(out.data(), out.data(), cols);
        const float s = canonical_nan(kernels::sum(out.data(), cols, kReduceBlock));
        for (std::size_t c = 0; c < cols; ++c) {
            out[c] = out[c] / s;
        }
    }
    return p;
}

Tensor causal_attention(const Tensor& q, const Tensor& k, const Tensor& v) {
    if (!available()) {
        return ref::causal_attention(q, k, v);
    }
    require(q.shape().rank() == 2 && k.shape() == q.shape(), "aios::nn::avx2::causal_attention: q, k must be [t, d]");
    require(v.shape().rank() == 2 && v.shape()[0] == q.shape()[0],
            "aios::nn::avx2::causal_attention: v must be [t, dv]");
    const std::size_t t = q.shape()[0];
    const std::size_t d = q.shape()[1];
    require(d > 0, "aios::nn::avx2::causal_attention: head width must be positive");
    const std::size_t dv = v.shape()[1];
    Tensor out(Shape{t, dv});
    if (t == 0) {
        return out;
    }
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));
    Tensor scores(Shape{t, t});
    const float* qp = q.data().data();
    const float* kp = k.data().data();
    for (std::size_t i = 0; i < t; ++i) {
        for (std::size_t j = 0; j < t; ++j) {
            scores.at(i, j) = j > i ? -std::numeric_limits<float>::infinity()
                                    : canonical_nan(kernels::dot(qp + (i * d), kp + (j * d), d, kReduceBlock)) * scale;
        }
    }
    // As in the reference, row i reduces over the visible prefix j <= i only.
    const Tensor p = softmax_rows(scores);
    const float* pp = p.data().data();
    const float* vp = v.data().data();
    float* o = out.data().data();
    for (std::size_t i = 0; i < t; ++i) {
        std::size_t c = 0;
        for (; c + 8 <= dv; c += 8) {
            float* row = o + (i * dv) + c;
            kernels::matmul_row8(pp + (i * t), vp, i + 1, dv, c, row, kReduceBlock);
            for (std::size_t c8 = 0; c8 < 8; ++c8) {
                row[c8] = canonical_nan(row[c8]);
            }
        }
        for (; c < dv; ++c) {
            o[(i * dv) + c] = ref::dot_strided(pp + (i * t), 1, vp + c, dv, i + 1);
        }
    }
    return out;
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
std::expected<Tensor, TensorError> sparse_matmul(const Tensor& a, const Tensor& b) {
    return ref::sparse_matmul(a, b);
}
Tensor rms_norm_rows(const Tensor& x, const Tensor& gain, float eps) {
    return ref::rms_norm_rows(x, gain, eps);
}
Tensor causal_attention(const Tensor& q, const Tensor& k, const Tensor& v) {
    return ref::causal_attention(q, k, v);
}
void exp(std::span<const float> x, std::span<float> out) {
    if (x.size() != out.size()) {
        throw std::invalid_argument("aios::nn::avx2::exp: length mismatch");
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = math::exp(x[i]);
    }
}
Tensor softmax_rows(const Tensor& x) {
    return ref::softmax_rows(x);
}
std::expected<Tensor, TensorError> q8_matmul(const Tensor& x, const Q8Matrix& w_t) {
    return nn::q8_matmul(x, w_t);
}
std::expected<Tensor, TensorError> q4_matmul(const Tensor& x, const Q4Matrix& w_t) {
    return nn::q4_matmul(x, w_t);
}

#endif

}  // namespace aios::nn::avx2

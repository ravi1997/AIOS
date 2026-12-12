#include "aios/nn/attention.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "aios/nn/math.hpp"
#include "aios/nn/reduce.hpp"
#include "aios/nn/reference_ops.hpp"

namespace aios::nn::ref {
namespace {

void require(bool ok, const char* what) {
    if (!ok) {
        throw std::invalid_argument(what);
    }
}

}  // namespace

Tensor softmax_rows(const Tensor& x) {
    require(x.shape().rank() == 2, "aios::nn::ref::softmax_rows: need [rows, cols]");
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
        for (std::size_t c = 0; c < cols; ++c) {
            out[c] = math::exp(in[c] - m);
        }
        const float s = sum(std::span<const float>(out));
        for (std::size_t c = 0; c < cols; ++c) {
            out[c] = out[c] / s;
        }
    }
    return p;
}

Tensor rms_norm_rows(const Tensor& x, const Tensor& gain, float eps) {
    require(x.shape().rank() == 2, "aios::nn::ref::rms_norm_rows: need [rows, cols]");
    const std::size_t rows = x.shape()[0];
    const std::size_t cols = x.shape()[1];
    require(gain.shape() == Shape{cols}, "aios::nn::ref::rms_norm_rows: gain must be [cols]");
    Tensor y(x.shape());
    for (std::size_t r = 0; r < rows; ++r) {
        const auto in = x.data().subspan(r * cols, cols);
        const auto out = y.data().subspan(r * cols, cols);
        const float mean_sq = dot(in, in) / static_cast<float>(cols);
        // sqrt is correctly rounded by IEEE 754, so it is as deterministic as + and *.
        const float inv = 1.0F / std::sqrt(mean_sq + eps);
        for (std::size_t c = 0; c < cols; ++c) {
            const float scaled = in[c] * inv;
            out[c] = scaled * gain.data()[c];
        }
    }
    return y;
}

Tensor causal_attention(const Tensor& q, const Tensor& k, const Tensor& v) {
    require(q.shape().rank() == 2 && k.shape() == q.shape(), "aios::nn::ref::causal_attention: q, k must be [t, d]");
    require(v.shape().rank() == 2 && v.shape()[0] == q.shape()[0],
            "aios::nn::ref::causal_attention: v must be [t, dv]");
    const std::size_t t = q.shape()[0];
    const std::size_t d = q.shape()[1];
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));
    Tensor scores(Shape{t, t});
    for (std::size_t i = 0; i < t; ++i) {
        for (std::size_t j = 0; j < t; ++j) {
            scores.at(i, j) = j > i ? -std::numeric_limits<float>::infinity()
                                    : dot(q.data().subspan(i * d, d), k.data().subspan(j * d, d)) * scale;
        }
    }
    auto out = matmul(softmax_rows(scores), v);
    require(out.has_value(), "aios::nn::ref::causal_attention: shape");
    return *std::move(out);
}

}  // namespace aios::nn::ref

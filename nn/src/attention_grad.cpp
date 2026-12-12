#include "aios/nn/attention_grad.hpp"

#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

#include "aios/nn/attention.hpp"
#include "aios/nn/math.hpp"
#include "aios/nn/reduce.hpp"

namespace aios::nn::ref {
namespace {

void require(bool ok, const char* what) {
    if (!ok) {
        throw std::invalid_argument(what);
    }
}

std::span<const float> row(const Tensor& t, std::size_t r) {
    const std::size_t cols = t.shape()[1];
    return t.data().subspan(r * cols, cols);
}

}  // namespace

Tensor softmax_rows_backward(const Tensor& y, const Tensor& dy) {
    require(y.shape().rank() == 2 && dy.shape() == y.shape(), "aios::nn::ref::softmax_rows_backward: shape mismatch");
    const std::size_t cols = y.shape()[1];
    Tensor dx(y.shape());
    for (std::size_t r = 0; r < y.shape()[0]; ++r) {
        const float s = dot(row(dy, r), row(y, r));
        for (std::size_t c = 0; c < cols; ++c) {
            dx.at(r, c) = y.at(r, c) * (dy.at(r, c) - s);
        }
    }
    return dx;
}

RmsNormGrad rms_norm_rows_backward(const Tensor& x, const Tensor& gain, float eps, const Tensor& dy) {
    require(x.shape().rank() == 2 && dy.shape() == x.shape() && gain.shape() == Shape{x.shape()[1]},
            "aios::nn::ref::rms_norm_rows_backward: shape mismatch");
    const std::size_t rows = x.shape()[0];
    const std::size_t cols = x.shape()[1];
    const auto n = static_cast<float>(cols);
    RmsNormGrad g{.dx = Tensor(x.shape()), .dgain = Tensor(Shape{cols})};
    Tensor xhat(x.shape());  // x * inv, as in the forward pass
    Tensor a(Shape{cols});   // dy * gain for one row
    for (std::size_t r = 0; r < rows; ++r) {
        const auto in = row(x, r);
        const float mean_sq = dot(in, in) / n;
        const float inv = 1.0F / std::sqrt(mean_sq + eps);
        for (std::size_t c = 0; c < cols; ++c) {
            xhat.at(r, c) = in[c] * inv;
            a.data()[c] = dy.at(r, c) * gain.data()[c];
        }
        // dx = inv * a - x * inv^3 * dot(a, x) / n
        const float k = ((inv * inv) * inv) * (dot(a.data(), in) / n);
        for (std::size_t c = 0; c < cols; ++c) {
            g.dx.at(r, c) = (inv * a.data()[c]) - (in[c] * k);
        }
    }
    for (std::size_t c = 0; c < cols; ++c) {
        g.dgain.data()[c] = dot_strided(&dy.data()[c], cols, &xhat.data()[c], cols, rows);
    }
    return g;
}

AttentionGrad causal_attention_backward(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& dout) {
    require(q.shape().rank() == 2 && k.shape() == q.shape() && q.shape()[1] > 0 && v.shape().rank() == 2 &&
                v.shape()[0] == q.shape()[0] && dout.shape() == v.shape(),
            "aios::nn::ref::causal_attention_backward: shape mismatch");
    const std::size_t t = q.shape()[0];
    const std::size_t d = q.shape()[1];
    const std::size_t dv = v.shape()[1];
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));
    Tensor scores(Shape{t, t});  // exactly as the forward pass
    for (std::size_t i = 0; i < t; ++i) {
        for (std::size_t j = 0; j < t; ++j) {
            scores.at(i, j) = j > i ? -std::numeric_limits<float>::infinity() : dot(row(q, i), row(k, j)) * scale;
        }
    }
    const Tensor p = softmax_rows(scores);
    // dP[i][j] = dot(dout[i], v[j]) for j <= i; masked entries have p = 0 and get no gradient.
    Tensor dp(Shape{t, t});
    for (std::size_t i = 0; i < t; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            dp.at(i, j) = dot(row(dout, i), row(v, j));
        }
    }
    const Tensor ds = softmax_rows_backward(p, dp);
    AttentionGrad g{.dq = Tensor(q.shape()), .dk = Tensor(k.shape()), .dv = Tensor(v.shape())};
    for (std::size_t j = 0; j < t; ++j) {
        for (std::size_t c = 0; c < dv; ++c) {  // dv[j] = sum over i >= j of p[i][j] * dout[i]
            g.dv.at(j, c) = dot_strided(&p.data()[(j * t) + j], t, &dout.data()[(j * dv) + c], dv, t - j);
        }
    }
    for (std::size_t i = 0; i < t; ++i) {
        for (std::size_t c = 0; c < d; ++c) {  // dq[i] = scale * sum over j <= i of ds[i][j] * k[j]
            g.dq.at(i, c) = dot_strided(&ds.data()[i * t], 1, &k.data()[c], d, i + 1) * scale;
        }
    }
    for (std::size_t j = 0; j < t; ++j) {
        for (std::size_t c = 0; c < d; ++c) {  // dk[j] = scale * sum over i >= j of ds[i][j] * q[i]
            g.dk.at(j, c) = dot_strided(&ds.data()[(j * t) + j], t, &q.data()[(j * d) + c], d, t - j) * scale;
        }
    }
    return g;
}

Tensor silu_backward(const Tensor& x, const Tensor& dy) {
    require(dy.shape() == x.shape(), "aios::nn::ref::silu_backward: shape mismatch");
    Tensor dx(x.shape());
    for (std::size_t i = 0; i < x.numel(); ++i) {
        const float xi = x.data()[i];
        const float s = math::sigmoid(xi);
        dx.data()[i] = dy.data()[i] * (s * (1.0F + (xi * (1.0F - s))));
    }
    return dx;
}

}  // namespace aios::nn::ref

#include "aios/nn/quant.hpp"

#include <stdexcept>

namespace aios::nn {

QuantizedMatrix quantize_rows(const Tensor& x) {
    if (x.shape().rank() != 2) {
        throw std::invalid_argument("aios::nn::quantize_rows: need [rows, cols]");
    }
    QuantizedMatrix q{.rows = x.shape()[0], .cols = x.shape()[1], .values = {}, .scales = {}};
    q.values.resize(x.numel());
    q.scales.resize(q.rows);
    for (std::size_t r = 0; r < q.rows; ++r) {
        const auto row = x.data().subspan(r * q.cols, q.cols);
        float max_abs = 0.0F;
        for (const float v : row) {
            const float a = v < 0.0F ? -v : v;
            max_abs = a > max_abs ? a : max_abs;
        }
        if (max_abs == 0.0F) {
            continue;  // scale 0, values 0
        }
        const float scale = max_abs / 127.0F;
        q.scales[r] = scale;
        for (std::size_t c = 0; c < q.cols; ++c) {
            const float t = row[c] / scale;
            auto v = static_cast<int>(t >= 0.0F ? t + 0.5F : t - 0.5F);  // half away from zero
            v = v > 127 ? 127 : v;  // |t| <= 127 up to rounding; clamp keeps -128 out
            v = v < -127 ? -127 : v;
            q.values[(r * q.cols) + c] = static_cast<std::int8_t>(v);
        }
    }
    return q;
}

Tensor dequantize(const QuantizedMatrix& q) {
    Tensor t(Shape{q.rows, q.cols});
    for (std::size_t r = 0; r < q.rows; ++r) {
        for (std::size_t c = 0; c < q.cols; ++c) {
            t.at(r, c) = static_cast<float>(q.values[(r * q.cols) + c]) * q.scales[r];
        }
    }
    return t;
}

std::int32_t int_dot(const QuantizedMatrix& a, std::size_t i, const QuantizedMatrix& b, std::size_t j) {
    if (a.cols != b.cols || a.cols > kMaxQuantK) {
        throw std::invalid_argument("aios::nn::int_dot: width mismatch or too long");
    }
    std::int32_t acc = 0;
    for (std::size_t p = 0; p < a.cols; ++p) {
        acc += std::int32_t{a.values[(i * a.cols) + p]} * std::int32_t{b.values[(j * b.cols) + p]};
    }
    return acc;
}

Tensor qmatmul(const Tensor& x, const QuantizedMatrix& w_t) {
    if (x.shape().rank() != 2 || x.shape()[1] != w_t.cols || w_t.cols > kMaxQuantK) {
        throw std::invalid_argument("aios::nn::qmatmul: x must be [m, k] with k = w_t.cols <= kMaxQuantK");
    }
    const QuantizedMatrix xq = quantize_rows(x);
    Tensor y(Shape{xq.rows, w_t.rows});
    for (std::size_t i = 0; i < xq.rows; ++i) {
        for (std::size_t j = 0; j < w_t.rows; ++j) {
            const auto acc = static_cast<float>(int_dot(xq, i, w_t, j));  // exact below 2^24, else one rounding
            const float scaled = acc * xq.scales[i];
            y.at(i, j) = scaled * w_t.scales[j];
        }
    }
    return y;
}

}  // namespace aios::nn

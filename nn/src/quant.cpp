#include "aios/nn/quant.hpp"

#include <cmath>
#include <stdexcept>

namespace aios::nn {

namespace {

/// The aggregate is public, so every entry point checks that its storage matches its dimensions.
void validate(const QuantizedMatrix& q, const char* what) {
    std::size_t count = 0;
    if (__builtin_mul_overflow(q.rows, q.cols, &count) || q.values.size() != count || q.scales.size() != q.rows) {
        throw std::invalid_argument(what);
    }
}

}  // namespace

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
            if (!std::isfinite(v)) {
                throw std::invalid_argument("aios::nn::quantize_rows: non-finite element");
            }
            const float a = v < 0.0F ? -v : v;
            max_abs = a > max_abs ? a : max_abs;
        }
        const float scale = max_abs / 127.0F;
        if (scale == 0.0F) {
            continue;  // all zero, or so small the scale underflows: scale 0, values 0
        }
        q.scales[r] = scale;
        for (std::size_t c = 0; c < q.cols; ++c) {
            // The offset is added in double, which is exact for any float, so a value just below a
            // half step stays below it. Clamping before the conversion keeps it defined.
            auto t = static_cast<double>(row[c] / scale);
            t = t >= 0.0 ? t + 0.5 : t - 0.5;  // half away from zero (truncated below)
            t = t > 127.0 ? 127.0 : t;
            t = t < -127.0 ? -127.0 : t;  // keeps -128 out
            const auto v = static_cast<int>(t);
            q.values[(r * q.cols) + c] = static_cast<std::int8_t>(v);
        }
    }
    return q;
}

Tensor dequantize(const QuantizedMatrix& q) {
    validate(q, "aios::nn::dequantize: storage does not match [rows, cols]");
    Tensor t(Shape{q.rows, q.cols});
    for (std::size_t r = 0; r < q.rows; ++r) {
        for (std::size_t c = 0; c < q.cols; ++c) {
            t.at(r, c) = static_cast<float>(q.values[(r * q.cols) + c]) * q.scales[r];
        }
    }
    return t;
}

std::int32_t int_dot(const QuantizedMatrix& a, std::size_t i, const QuantizedMatrix& b, std::size_t j) {
    validate(a, "aios::nn::int_dot: storage does not match [rows, cols]");
    validate(b, "aios::nn::int_dot: storage does not match [rows, cols]");
    if (a.cols != b.cols || a.cols > kMaxQuantK || i >= a.rows || j >= b.rows) {
        throw std::invalid_argument("aios::nn::int_dot: width mismatch, too long, or row out of range");
    }
    std::int32_t acc = 0;
    for (std::size_t p = 0; p < a.cols; ++p) {
        acc += std::int32_t{a.values[(i * a.cols) + p]} * std::int32_t{b.values[(j * b.cols) + p]};
    }
    return acc;
}

Tensor qmatmul(const Tensor& x, const QuantizedMatrix& w_t) {
    validate(w_t, "aios::nn::qmatmul: storage does not match [rows, cols]");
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

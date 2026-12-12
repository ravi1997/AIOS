#include "aios/nn/q8.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "aios/nn/reduce.hpp"

namespace aios::nn {

namespace {

/// Row r of w, dequantised into out (w.cols floats).
void dequantize_row(const Q8Matrix& w, std::size_t r, std::span<float> out) noexcept {
    const std::size_t blocks = w.cols / kQ8Block;
    for (std::size_t b = 0; b < blocks; ++b) {
        const float d = f16_to_f32(w.scales[(r * blocks) + b]);
        for (std::size_t j = 0; j < kQ8Block; ++j) {
            const std::size_t c = (b * kQ8Block) + j;
            out[c] = d * static_cast<float>(w.values[(r * w.cols) + c]);
        }
    }
}

}  // namespace

bool well_formed(const Q8Matrix& w) noexcept {
    if (w.cols % kQ8Block != 0 || (w.cols != 0 && w.rows > w.values.max_size() / w.cols)) {
        return false;
    }
    return w.values.size() == w.rows * w.cols && w.scales.size() == w.rows * (w.cols / kQ8Block);
}

Q8Matrix quantize_q8_0(const Tensor& w) {
    if (w.shape().rank() != 2 || w.shape()[1] % kQ8Block != 0) {
        throw std::invalid_argument("aios::nn::quantize_q8_0: need [rows, cols] with whole blocks");
    }
    Q8Matrix q{.rows = w.shape()[0], .cols = w.shape()[1], .scales = {}, .values = {}};
    q.scales.resize(q.rows * (q.cols / kQ8Block));
    q.values.resize(w.numel());
    for (std::size_t b = 0; b < q.scales.size(); ++b) {
        const auto x = w.data().subspan(b * kQ8Block, kQ8Block);
        float amax = 0.0F;
        for (const float v : x) {
            if (!std::isfinite(v)) {
                throw std::invalid_argument("aios::nn::quantize_q8_0: non-finite element");
            }
            const float a = v < 0.0F ? -v : v;
            amax = a > amax ? a : amax;
        }
        const float d = amax / 127.0F;
        const float id = d != 0.0F ? 1.0F / d : 0.0F;
        q.scales[b] = f32_to_f16(d);
        for (std::size_t j = 0; j < kQ8Block; ++j) {
            // Half away from zero; the offset is added in double, exact for any float. Clamped before
            // the conversion so it stays defined.
            auto t = static_cast<double>(x[j] * id);
            t = t >= 0.0 ? t + 0.5 : t - 0.5;
            t = t > 127.0 ? 127.0 : t;
            t = t < -127.0 ? -127.0 : t;
            q.values[(b * kQ8Block) + j] = static_cast<std::int8_t>(static_cast<int>(t));
        }
    }
    return q;
}

Tensor dequantize(const Q8Matrix& w) {
    if (!well_formed(w)) {
        throw std::invalid_argument("aios::nn::dequantize: malformed Q8Matrix");
    }
    Tensor out(Shape{w.rows, w.cols});
    for (std::size_t r = 0; r < w.rows; ++r) {
        dequantize_row(w, r, out.data().subspan(r * w.cols, w.cols));
    }
    return out;
}

std::expected<Tensor, TensorError> q8_matmul(const Tensor& x, const Q8Matrix& w_t) {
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
    std::vector<float> row(k);
    for (std::size_t j = 0; j < n; ++j) {
        dequantize_row(w_t, j, row);
        for (std::size_t i = 0; i < m; ++i) {
            out.data()[(i * n) + j] = ref::dot(x.data().subspan(i * k, k), row);
        }
    }
    return out;
}

std::expected<Q8Matrix, GgufError> read_q8_0_tensor(const GgufFile& file, std::span<const std::uint8_t> bytes,
                                                    std::string_view name) {
    const GgufTensorInfo* t = file.tensor(name);
    if (t == nullptr) {
        return std::unexpected(GgufError::NoSuchTensor);
    }
    if (t->type != GgmlType::Q8_0) {
        return std::unexpected(GgufError::UnsupportedTensorType);
    }
    if (t->dims.empty() || t->dims.size() > 2) {
        return std::unexpected(GgufError::UnsupportedRank);
    }
    // parse_gguf checked that the dims are whole blocks and the bytes lie inside the buffer it parsed;
    // check again in case `bytes` is a different (shorter) buffer.
    if (file.data_offset > bytes.size() || t->offset > bytes.size() - file.data_offset ||
        t->bytes > bytes.size() - file.data_offset - t->offset) {
        return std::unexpected(GgufError::TensorOutOfRange);
    }
    Q8Matrix w{.rows = t->dims.size() == 2 ? t->dims[1] : 1, .cols = t->dims[0], .scales = {}, .values = {}};
    const std::size_t blocks = w.rows * (w.cols / kQ8Block);
    w.scales.resize(blocks);
    w.values.resize(w.rows * w.cols);
    const std::uint8_t* p = bytes.data() + file.data_offset + t->offset;
    for (std::size_t b = 0; b < blocks; ++b, p += 2 + kQ8Block) {
        w.scales[b] = static_cast<std::uint16_t>(p[0] | (p[1] << 8U));
        std::memcpy(&w.values[b * kQ8Block], p + 2, kQ8Block);
    }
    return w;
}

}  // namespace aios::nn

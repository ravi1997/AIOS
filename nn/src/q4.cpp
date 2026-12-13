#include "aios/nn/q4.hpp"

#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>

#include "aios/nn/gguf.hpp"
#include "aios/nn/reduce.hpp"

namespace aios::nn {

namespace {

constexpr std::size_t kQ4BlockBytes = kQ4Block / 2;

/// Row r of w, dequantised into out (w.cols floats).
void dequantize_row(const Q4Matrix& w, std::size_t r, std::span<float> out) noexcept {
    const std::size_t blocks = w.cols / kQ4Block;
    for (std::size_t b = 0; b < blocks; ++b) {
        const std::size_t block = (r * blocks) + b;
        const float d = f16_to_f32(w.scales[block]);
        const std::uint8_t* qs = &w.quants[block * kQ4BlockBytes];
        float* o = &out[b * kQ4Block];
        for (std::size_t j = 0; j < kQ4BlockBytes; ++j) {
            const int lo = qs[j] & 0x0F;  // uint8_t promotes to int
            const int hi = qs[j] >> 4;
            o[j] = static_cast<float>(lo - 8) * d;
            o[j + kQ4BlockBytes] = static_cast<float>(hi - 8) * d;
        }
    }
}

std::uint8_t code(float x, float id) noexcept {
    const float t = (x * id) + 8.5F;  // in [0.5, 16.5]: truncation is defined
    const int q = static_cast<int>(t);
    return static_cast<std::uint8_t>(q < 15 ? q : 15);
}

}  // namespace

bool well_formed(const Q4Matrix& w) noexcept {
    if (w.cols % kQ4Block != 0 || (w.cols != 0 && w.rows > w.quants.max_size() / w.cols)) {
        return false;
    }
    return w.quants.size() == w.rows * w.cols / 2 && w.scales.size() == w.rows * (w.cols / kQ4Block);
}

Q4Matrix quantize_q4_0(const Tensor& w) {
    if (w.shape().rank() != 2 || w.shape()[1] % kQ4Block != 0) {
        throw std::invalid_argument("aios::nn::quantize_q4_0: need [rows, cols] with whole blocks");
    }
    Q4Matrix q{.rows = w.shape()[0], .cols = w.shape()[1], .scales = {}, .quants = {}};
    q.scales.resize(q.rows * (q.cols / kQ4Block));
    q.quants.resize(w.numel() / 2);
    for (std::size_t b = 0; b < q.scales.size(); ++b) {
        const auto x = w.data().subspan(b * kQ4Block, kQ4Block);
        float amax = 0.0F;
        float m = 0.0F;
        for (const float v : x) {
            if (!std::isfinite(v)) {
                throw std::invalid_argument("aios::nn::quantize_q4_0: non-finite element");
            }
            const float a = v < 0.0F ? -v : v;
            if (a > amax) {
                amax = a;
                m = v;
            }
        }
        const float d = m / -8.0F;
        const float id = d != 0.0F ? 1.0F / d : 0.0F;
        q.scales[b] = f32_to_f16(d);
        for (std::size_t j = 0; j < kQ4BlockBytes; ++j) {
            const auto lo = code(x[j], id);
            const auto hi = code(x[j + kQ4BlockBytes], id);
            q.quants[(b * kQ4BlockBytes) + j] = static_cast<std::uint8_t>(lo | (hi << 4U));
        }
    }
    return q;
}

Tensor dequantize(const Q4Matrix& w) {
    if (!well_formed(w)) {
        throw std::invalid_argument("aios::nn::dequantize: malformed Q4Matrix");
    }
    Tensor out(Shape{w.rows, w.cols});
    for (std::size_t r = 0; r < w.rows; ++r) {
        dequantize_row(w, r, out.data().subspan(r * w.cols, w.cols));
    }
    return out;
}

std::expected<Tensor, TensorError> q4_matmul(const Tensor& x, const Q4Matrix& w_t) {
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

std::expected<Q4Matrix, GgufError> read_q4_0_tensor(const GgufFile& file, std::span<const std::uint8_t> bytes,
                                                    std::string_view name) {
    const GgufTensorInfo* t = file.tensor(name);
    if (t == nullptr) {
        return std::unexpected(GgufError::NoSuchTensor);
    }
    if (t->type != GgmlType::Q4_0) {
        return std::unexpected(GgufError::UnsupportedTensorType);
    }
    if (t->dims.empty() || t->dims.size() > 2) {
        return std::unexpected(GgufError::UnsupportedRank);
    }
    // parse_gguf checked whole blocks and bounds against the buffer it parsed; `bytes` may differ.
    if (file.data_offset > bytes.size() || t->offset > bytes.size() - file.data_offset ||
        t->bytes > bytes.size() - file.data_offset - t->offset) {
        return std::unexpected(GgufError::TensorOutOfRange);
    }
    Q4Matrix w{.rows = t->dims.size() == 2 ? t->dims[1] : 1, .cols = t->dims[0], .scales = {}, .quants = {}};
    const std::size_t blocks = w.rows * (w.cols / kQ4Block);
    w.scales.resize(blocks);
    w.quants.resize(blocks * kQ4BlockBytes);
    const std::uint8_t* p = bytes.data() + file.data_offset + t->offset;
    for (std::size_t b = 0; b < blocks; ++b, p += 2 + kQ4BlockBytes) {
        w.scales[b] = static_cast<std::uint16_t>(p[0] | (p[1] << 8U));
        std::memcpy(&w.quants[b * kQ4BlockBytes], p + 2, kQ4BlockBytes);
    }
    return w;
}

}  // namespace aios::nn

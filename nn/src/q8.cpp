#include "aios/nn/q8.hpp"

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

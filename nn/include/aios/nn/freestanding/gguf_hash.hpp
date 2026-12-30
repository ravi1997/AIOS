#pragma once

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/q8_transformer.hpp"

/// The FNV-1a 64 of the GGUF file save_gguf(model, GgufWeights::Q8_0) writes (roadmap M5.46d),
/// computed by streaming the same bytes from a Q8TransformerRef without building the file: the
/// header, the architecture and configuration keys, each tensor's name, dims, type and offset, and
/// the 32-byte aligned data. A freestanding server can so check its baked weights are the GGUF file
/// its Info names. Must follow nn/src/gguf_transformer.cpp byte for byte; a hosted test compares them.
namespace aios::nn::fs {

namespace detail {

/// FNV-1a 64 over a byte stream, counting bytes for GGUF's alignment padding.
class GgufHasher {
public:
    void byte(std::uint64_t b) noexcept {
        h_ ^= b & 0xFFU;
        h_ *= 0x100000001b3ULL;
        ++n_;
    }
    void num(std::uint64_t v, int bytes) noexcept {
        for (int i = 0; i < bytes; ++i) {
            byte(v >> (8 * i));
        }
    }
    /// A GGUF string: u64 length, then the bytes. `parts` concatenated, `count` of them.
    void str(const char* const* parts, std::size_t count) noexcept {
        // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        std::uint64_t len = 0;
        for (std::size_t p = 0; p < count; ++p) {
            for (const char* c = parts[p]; *c != '\0'; ++c) {
                ++len;
            }
        }
        num(len, 8);
        for (std::size_t p = 0; p < count; ++p) {
            for (const char* c = parts[p]; *c != '\0'; ++c) {
                byte(static_cast<unsigned char>(*c));
            }
        }
        // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    }
    void str(const char* s) noexcept { str(&s, 1); }
    void pad() noexcept {
        while (n_ % 32 != 0) {
            byte(0);
        }
    }
    void floats(const float* x, std::size_t n) noexcept {
        for (std::size_t i = 0; i < n; ++i) {
            num(__builtin_bit_cast(std::uint32_t, x[i]), 4);  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        }
    }
    /// Q8_0 blocks as ggml stores them: each F16 scale followed by its 32 int8 values.
    void q8(const Q8Ref& w) noexcept {
        // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
        const std::size_t blocks = w.rows * (w.cols / kQ8Block);
        for (std::size_t b = 0; b < blocks; ++b) {
            num(w.scales[b], 2);
            for (std::size_t j = 0; j < kQ8Block; ++j) {
                byte(static_cast<std::uint8_t>(w.values[(b * kQ8Block) + j]));
            }
        }
        // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    }
    [[nodiscard]] std::uint64_t value() const noexcept { return h_; }

private:
    std::uint64_t h_ = 0xcbf29ce484222325ULL;
    std::uint64_t n_ = 0;
};

/// One tensor in TinyTransformer::parameters() order: its GGUF name pieces, dims (fastest first)
/// and data, F32 values or a Q8_0 matrix.
struct GgufTensor {
    const char* prefix;  ///< "blk." for a layer tensor, else the whole name
    const char* suffix;  ///< ".attn_q.weight" and so on for a layer tensor
    bool in_layer;
    std::uint64_t dims[2];  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    std::uint32_t rank;
    const float* f32;  ///< null for a Q8_0 matrix
    Q8Ref q8;
};

/// Decimal digits of v into buf (at least 20 chars), NUL-terminated.
inline void decimal(std::size_t v, char* buf) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    char rev[24];  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    std::size_t n = 0;
    do {
        rev[n++] = static_cast<char>('0' + (v % 10));
        v /= 10;
    } while (v != 0);
    for (std::size_t i = 0; i < n; ++i) {
        buf[i] = rev[n - 1 - i];
    }
    buf[n] = '\0';
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

/// Visits the model's tensors in parameters() order; layer tensors get their layer index.
template <typename F>
inline void each_tensor(const Q8TransformerRef& m, const F& visit) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    const std::uint64_t d = m.d_model;
    const auto f32 = [](const char* name, std::uint64_t d0, std::uint64_t d1, std::uint32_t rank, const float* x) {
        return GgufTensor{name, "", false, {d0, d1}, rank, x, Q8Ref{nullptr, nullptr, 0, 0}};
    };
    const auto mat = [](const char* prefix, const char* suffix, bool in_layer, const Q8Ref& w) {
        return GgufTensor{prefix, suffix, in_layer, {w.cols, w.rows}, 2, nullptr, w};
    };
    visit(f32("token_embd.weight", d, m.vocab, 2, m.tok_emb), 0);
    visit(f32("position_embd.weight", d, m.max_seq, 2, m.pos_emb), 0);
    for (std::size_t l = 0; l < m.n_layers; ++l) {
        const Q8LayerRef& layer = m.layers[l];
        visit(GgufTensor{"blk.", ".attn_norm.weight", true, {d, 0}, 1, layer.attn_gain, Q8Ref{nullptr, nullptr, 0, 0}},
              l);
        visit(mat("blk.", ".attn_q.weight", true, layer.wq), l);
        visit(mat("blk.", ".attn_k.weight", true, layer.wk), l);
        visit(mat("blk.", ".attn_v.weight", true, layer.wv), l);
        visit(mat("blk.", ".attn_output.weight", true, layer.wo), l);
        visit(GgufTensor{"blk.", ".ffn_norm.weight", true, {d, 0}, 1, layer.mlp_gain, Q8Ref{nullptr, nullptr, 0, 0}},
              l);
        visit(mat("blk.", ".ffn_up.weight", true, layer.w1), l);
        visit(mat("blk.", ".ffn_down.weight", true, layer.w2), l);
    }
    visit(f32("output_norm.weight", d, 0, 1, m.final_gain), 0);
    visit(mat("output.weight", "", false, m.w_out), 0);
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

/// Bytes of a tensor's data, before padding.
[[nodiscard]] inline std::uint64_t data_bytes(const GgufTensor& t) noexcept {
    if (t.f32 != nullptr) {
        return 4 * (t.rank == 1 ? t.dims[0] : t.dims[0] * t.dims[1]);
    }
    return (t.q8.rows * t.q8.cols / kQ8Block) * (2 + kQ8Block);
}

}  // namespace detail

/// fnv1a64 of save_gguf(model, GgufWeights::Q8_0) for the model `m` is (M5.46d), or 0 when its
/// shapes do not fit (q8_shapes_ok).
[[nodiscard]] inline std::uint64_t gguf_q8_file_hash(const Q8TransformerRef& m) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-constant-array-index,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
    if (!q8_shapes_ok(m)) {
        return 0;
    }
    detail::GgufHasher w;
    w.num(0x46554747U, 4);  // "GGUF"
    w.num(3, 4);
    w.num(2 + (8 * m.n_layers) + 2, 8);  // tensors
    w.num(1 + 6, 8);                     // keys: architecture and six configuration values
    constexpr std::uint32_t kTypeString = 8;
    constexpr std::uint32_t kTypeU64 = 10;
    w.str("general.architecture");
    w.num(kTypeString, 4);
    w.str("aios-tiny");
    const char* keys[6] = {".vocab_size",          ".embedding_length", ".head_count",
                           ".feed_forward_length", ".block_count",      ".context_length"};
    const std::size_t values[6] = {m.vocab, m.d_model, m.n_heads, m.d_ff, m.n_layers, m.max_seq};
    for (std::size_t i = 0; i < 6; ++i) {
        const char* parts[2] = {"aios-tiny", keys[i]};
        w.str(parts, 2);
        w.num(kTypeU64, 4);
        w.num(values[i], 8);
    }
    std::uint64_t offset = 0;
    detail::each_tensor(m, [&w, &offset](const detail::GgufTensor& t, std::size_t layer) {
        char index[24];
        detail::decimal(layer, index);
        const char* parts[3] = {t.prefix, index, t.suffix};
        if (t.in_layer) {
            w.str(parts, 3);
        } else {
            w.str(t.prefix);
        }
        w.num(t.rank, 4);
        for (std::uint32_t i = 0; i < t.rank; ++i) {
            w.num(t.dims[i], 8);
        }
        w.num(t.f32 != nullptr ? 0U : 8U, 4);  // GgmlType F32 or Q8_0
        w.num(offset, 8);
        offset += (detail::data_bytes(t) + 31) / 32 * 32;
    });
    w.pad();
    detail::each_tensor(m, [&w](const detail::GgufTensor& t, std::size_t) {
        if (t.f32 != nullptr) {
            w.floats(t.f32, t.rank == 1 ? t.dims[0] : t.dims[0] * t.dims[1]);
        } else {
            w.q8(t.q8);
        }
        w.pad();
    });
    return w.value();
    // NOLINTEND(cppcoreguidelines-pro-bounds-constant-array-index,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
}

}  // namespace aios::nn::fs

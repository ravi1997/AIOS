#include "aios/nn/model_file.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <optional>
#include <stdexcept>

namespace aios::nn {

namespace {

constexpr std::array<std::uint8_t, 8> kMagic{'A', 'I', 'O', 'S', 'M', 'D', 'L', 0};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint32_t kKindTinyTransformer = 1;

void put(std::vector<std::uint8_t>& out, std::uint64_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) {
        out.push_back(static_cast<std::uint8_t>(v & 0xffU));
        v >>= 8U;
    }
}

/// Bounds-checked little-endian reader.
class Reader {
public:
    explicit Reader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

    [[nodiscard]] std::expected<std::uint64_t, ModelFileError> get(std::size_t n) {
        if (bytes_.size() - pos_ < n) {
            return std::unexpected(ModelFileError::Truncated);
        }
        std::uint64_t v = 0;
        for (std::size_t i = n; i-- > 0;) {
            v = (v << 8U) | bytes_[pos_ + i];
        }
        pos_ += n;
        return v;
    }
    [[nodiscard]] std::size_t pos() const noexcept { return pos_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return bytes_.size() - pos_; }

private:
    std::span<const std::uint8_t> bytes_;
    std::size_t pos_{0};
};

/// Number of weights a configuration implies, or nothing when the count overflows.
std::optional<std::uint64_t> weight_count(const TransformerConfig& c) {
    std::uint64_t total = 0;
    bool overflow = false;
    const auto add = [&](std::uint64_t a, std::uint64_t b, std::uint64_t times) {
        std::uint64_t ab = 0;
        std::uint64_t all = 0;
        overflow = overflow || __builtin_mul_overflow(a, b, &ab) || __builtin_mul_overflow(ab, times, &all) ||
                   __builtin_add_overflow(total, all, &total);
    };
    add(c.vocab, c.d_model, 2);    // token embedding and output projection
    add(c.max_seq, c.d_model, 1);  // position embedding
    add(c.d_model, 1, 1);          // final gain
    for (int i = 0; i < 4; ++i) {
        add(c.d_model, c.d_model, c.n_layers);  // wq, wk, wv, wo
    }
    add(c.d_model, 2, c.n_layers);  // attention and MLP gains
    for (int i = 0; i < 2; ++i) {
        add(c.d_model, c.d_ff, c.n_layers);  // w1, w2
    }
    if (overflow) {
        return std::nullopt;
    }
    return total;
}

}  // namespace

/// Grants the loader write access to a model's parameters.
class ModelFileAccess {
public:
    static std::vector<Tensor*> parameters(TinyTransformer& m) { return m.mutable_parameters(); }
};

std::uint64_t fnv1a64(std::span<const std::uint8_t> bytes) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const std::uint8_t b : bytes) {
        h ^= b;
        h *= 0x100000001b3ULL;
    }
    return h;
}

std::uint64_t model_file_hash(std::span<const std::uint8_t> file) noexcept {
    if (file.size() < 8) {
        return 0;
    }
    std::uint64_t v = 0;
    for (std::size_t i = 8; i-- > 0;) {
        v = (v << 8U) | file[file.size() - 8 + i];
    }
    return v;
}

std::vector<std::uint8_t> save_model(const TinyTransformer& model) {
    std::vector<std::uint8_t> out(kMagic.begin(), kMagic.end());
    put(out, kVersion, 4);
    put(out, kKindTinyTransformer, 4);
    const TransformerConfig& c = model.config();
    for (const std::size_t v : {c.vocab, c.d_model, c.n_heads, c.d_ff, c.n_layers, c.max_seq}) {
        put(out, v, 8);
    }
    const std::vector<const Tensor*> params = model.parameters();
    put(out, params.size(), 4);
    for (const Tensor* t : params) {
        put(out, t->shape().rank(), 4);
        for (std::size_t a = 0; a < t->shape().rank(); ++a) {
            put(out, t->shape()[a], 8);
        }
        for (const float v : t->data()) {
            put(out, std::bit_cast<std::uint32_t>(v), 4);
        }
    }
    put(out, fnv1a64(out), 8);
    return out;
}

std::expected<TinyTransformer, ModelFileError> load_model(std::span<const std::uint8_t> bytes) {
    Reader r(bytes);
    for (const std::uint8_t m : kMagic) {
        const auto b = r.get(1);
        if (!b) {
            return std::unexpected(b.error());
        }
        if (*b != m) {
            return std::unexpected(ModelFileError::BadMagic);
        }
    }
    const auto version = r.get(4);
    const auto kind = r.get(4);
    if (!version || !kind) {
        return std::unexpected(ModelFileError::Truncated);
    }
    if (*version != kVersion || *kind != kKindTinyTransformer) {
        return std::unexpected(ModelFileError::UnsupportedVersion);
    }
    std::array<std::uint64_t, 6> cfg{};
    for (std::uint64_t& v : cfg) {
        const auto x = r.get(8);
        if (!x) {
            return std::unexpected(x.error());
        }
        v = *x;
    }
    const TransformerConfig config{
        .vocab = cfg[0], .d_model = cfg[1], .n_heads = cfg[2], .d_ff = cfg[3], .n_layers = cfg[4], .max_seq = cfg[5]};
    // Reject a configuration whose weights cannot fit in the rest of the file before allocating them.
    const auto floats = weight_count(config);
    if (!floats || *floats > r.remaining() / 4) {
        return std::unexpected(floats ? ModelFileError::Truncated : ModelFileError::BadConfig);
    }
    auto model = [&config]() -> std::expected<TinyTransformer, ModelFileError> {
        try {
            return TinyTransformer(config, 0);
        } catch (const std::invalid_argument&) {
            return std::unexpected(ModelFileError::BadConfig);
        }
    }();
    if (!model) {
        return std::unexpected(model.error());
    }
    const std::vector<Tensor*> params = ModelFileAccess::parameters(*model);
    const auto count = r.get(4);
    if (!count) {
        return std::unexpected(count.error());
    }
    if (*count != params.size()) {
        return std::unexpected(ModelFileError::ShapeMismatch);
    }
    for (Tensor* t : params) {
        const auto rank = r.get(4);
        if (!rank) {
            return std::unexpected(rank.error());
        }
        if (*rank != t->shape().rank()) {
            return std::unexpected(ModelFileError::ShapeMismatch);
        }
        for (std::size_t a = 0; a < t->shape().rank(); ++a) {
            const auto dim = r.get(8);
            if (!dim) {
                return std::unexpected(dim.error());
            }
            if (*dim != t->shape()[a]) {
                return std::unexpected(ModelFileError::ShapeMismatch);
            }
        }
        for (float& v : t->data()) {
            const auto b = r.get(4);
            if (!b) {
                return std::unexpected(b.error());
            }
            v = std::bit_cast<float>(static_cast<std::uint32_t>(*b));
        }
    }
    const std::size_t content_end = r.pos();
    const auto stored = r.get(8);
    if (!stored) {
        return std::unexpected(stored.error());
    }
    if (r.remaining() != 0) {
        return std::unexpected(ModelFileError::TrailingBytes);
    }
    if (*stored != fnv1a64(bytes.first(content_end))) {
        return std::unexpected(ModelFileError::HashMismatch);
    }
    return model;
}

}  // namespace aios::nn

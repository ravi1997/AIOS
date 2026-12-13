#include "aios/nn/gguf_transformer.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "aios/nn/gguf.hpp"
#include "aios/nn/q4.hpp"
#include "aios/nn/q8.hpp"
#include "aios/nn/q8_transformer.hpp"
#include "aios/nn/reference_ops.hpp"

namespace aios::nn {

class GgufModelAccess {
public:
    static std::vector<Tensor*> parameters(TinyTransformer& m) { return m.mutable_parameters(); }
};

namespace {

constexpr std::uint64_t kAlignment = 32;
constexpr std::uint32_t kTypeString = 8;
constexpr std::uint32_t kTypeU64 = 10;
constexpr std::array<std::string_view, 6> kConfigKeys{".vocab_size",          ".embedding_length", ".head_count",
                                                      ".feed_forward_length", ".block_count",      ".context_length"};

/// One parameter as GGUF sees it, in TinyTransformer::parameters() order.
struct Slot {
    std::string name;
    bool transposed;  ///< stored one output per row: TinyTransformer's [in, out] written as [out, in]
};

std::vector<Slot> slots(std::size_t n_layers) {
    std::vector<Slot> s{{"token_embd.weight", false}, {"position_embd.weight", false}};
    constexpr std::array<std::pair<std::string_view, bool>, 8> kLayer{{{"attn_norm", false},
                                                                       {"attn_q", true},
                                                                       {"attn_k", true},
                                                                       {"attn_v", true},
                                                                       {"attn_output", true},
                                                                       {"ffn_norm", false},
                                                                       {"ffn_up", true},
                                                                       {"ffn_down", true}}};
    for (std::size_t l = 0; l < n_layers; ++l) {
        for (const auto& [name, t] : kLayer) {
            s.push_back({"blk." + std::to_string(l) + "." + std::string(name) + ".weight", t});
        }
    }
    s.push_back({"output_norm.weight", false});
    s.push_back({"output.weight", true});
    return s;
}

/// The ggml dims (fastest first) of a TinyTransformer tensor of shape `shape`.
std::vector<std::uint64_t> ggml_dims(const Shape& shape, bool transposed) {
    if (shape.rank() == 1) {
        return {shape[0]};
    }
    return transposed ? std::vector<std::uint64_t>{shape[0], shape[1]} : std::vector<std::uint64_t>{shape[1], shape[0]};
}

/// Expected TinyTransformer shapes, computed from the configuration without allocating weights.
std::vector<Shape> shapes(const TransformerConfig& c) {
    std::vector<Shape> s{Shape{c.vocab, c.d_model}, Shape{c.max_seq, c.d_model}};
    for (std::size_t l = 0; l < c.n_layers; ++l) {
        s.insert(s.end(), {Shape{c.d_model}, Shape{c.d_model, c.d_model}, Shape{c.d_model, c.d_model},
                           Shape{c.d_model, c.d_model}, Shape{c.d_model, c.d_model}, Shape{c.d_model},
                           Shape{c.d_model, c.d_ff}, Shape{c.d_ff, c.d_model}});
    }
    s.insert(s.end(), {Shape{c.d_model}, Shape{c.d_model, c.vocab}});
    return s;
}

class Writer {
public:
    template <class T>
    void num(T v) {
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            out_.push_back(static_cast<std::uint8_t>(static_cast<std::uint64_t>(v) >> (8U * i)));
        }
    }
    void str(std::string_view s) {
        num<std::uint64_t>(s.size());
        out_.insert(out_.end(), s.begin(), s.end());
    }
    void pad() {
        while (out_.size() % kAlignment != 0) {
            out_.push_back(0);
        }
    }
    void bytes(std::span<const std::uint8_t> b) { out_.insert(out_.end(), b.begin(), b.end()); }
    void floats(std::span<const float> v) {
        for (const float f : v) {
            num(std::bit_cast<std::uint32_t>(f));
        }
    }
    [[nodiscard]] std::vector<std::uint8_t> take() && { return std::move(out_); }

private:
    std::vector<std::uint8_t> out_;
};

std::uint64_t padded(std::uint64_t n) {
    return (n + kAlignment - 1) / kAlignment * kAlignment;
}

}  // namespace

std::vector<std::uint8_t> save_gguf(const TinyTransformer& model, GgufWeights weights) {
    const TransformerConfig& c = model.config();
    const std::vector<const Tensor*> params = model.parameters();
    const std::vector<Slot> names = slots(c.n_layers);

    // Encode every tensor first: its ggml type and data bytes.
    std::vector<std::pair<GgmlType, std::vector<std::uint8_t>>> data;
    for (std::size_t i = 0; i < params.size(); ++i) {
        Writer d;
        GgmlType type = GgmlType::F32;
        if (names[i].transposed) {
            const Tensor t = ref::transpose(*params[i]).value();
            if (weights == GgufWeights::Q8_0) {
                type = GgmlType::Q8_0;
                const Q8Matrix q = quantize_q8_0(t);  // throws on partial blocks
                for (std::size_t b = 0; b < q.scales.size(); ++b) {
                    d.num(q.scales[b]);
                    for (std::size_t j = 0; j < kQ8Block; ++j) {
                        d.num(static_cast<std::uint8_t>(q.values[(b * kQ8Block) + j]));
                    }
                }
            } else if (weights == GgufWeights::Q4_0) {
                type = GgmlType::Q4_0;
                const Q4Matrix q = quantize_q4_0(t);  // throws on partial blocks
                constexpr std::size_t kBytes = kQ4Block / 2;
                for (std::size_t b = 0; b < q.scales.size(); ++b) {
                    d.num(q.scales[b]);
                    for (std::size_t j = 0; j < kBytes; ++j) {
                        d.num(q.quants[(b * kBytes) + j]);
                    }
                }
            } else {
                d.floats(t.data());
            }
        } else {
            d.floats(params[i]->data());
        }
        data.emplace_back(type, std::move(d).take());
    }

    Writer w;
    w.num<std::uint32_t>(0x46554747U);  // "GGUF"
    w.num<std::uint32_t>(3);
    w.num<std::uint64_t>(params.size());
    w.num<std::uint64_t>(1 + kConfigKeys.size());
    w.str("general.architecture");
    w.num(kTypeString);
    w.str(kGgufTinyArchitecture);
    const std::array<std::size_t, 6> values{c.vocab, c.d_model, c.n_heads, c.d_ff, c.n_layers, c.max_seq};
    for (std::size_t i = 0; i < kConfigKeys.size(); ++i) {
        w.str(std::string(kGgufTinyArchitecture) + std::string(kConfigKeys.at(i)));
        w.num(kTypeU64);
        w.num<std::uint64_t>(values.at(i));
    }
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < params.size(); ++i) {
        const std::vector<std::uint64_t> dims = ggml_dims(params[i]->shape(), names[i].transposed);
        w.str(names[i].name);
        w.num<std::uint32_t>(static_cast<std::uint32_t>(dims.size()));
        for (const std::uint64_t d : dims) {
            w.num(d);
        }
        w.num(static_cast<std::uint32_t>(data[i].first));
        w.num(offset);
        offset += padded(data[i].second.size());
    }
    w.pad();
    for (const auto& [type, bytes] : data) {
        w.bytes(bytes);
        w.pad();
    }
    return std::move(w).take();
}

namespace {

/// Checks architecture, configuration and every tensor's name and dims; the tensors' types are the
/// caller's concern. After this, every weight the configuration implies lies inside the buffer.
std::expected<TransformerConfig, GgufModelError> checked_config(const GgufFile& file) {
    const GgufValue* arch = file.find("general.architecture");
    if (arch == nullptr || !std::holds_alternative<std::string>(*arch) ||
        std::get<std::string>(*arch) != kGgufTinyArchitecture) {
        return std::unexpected(GgufModelError::WrongArchitecture);
    }
    std::array<std::uint64_t, 6> cfg{};
    for (std::size_t i = 0; i < kConfigKeys.size(); ++i) {
        const GgufValue* v = file.find(std::string(kGgufTinyArchitecture) + std::string(kConfigKeys.at(i)));
        if (v == nullptr || !std::holds_alternative<std::uint64_t>(*v)) {
            return std::unexpected(GgufModelError::BadConfig);
        }
        cfg.at(i) = std::get<std::uint64_t>(*v);
    }
    const TransformerConfig config{
        .vocab = cfg[0], .d_model = cfg[1], .n_heads = cfg[2], .d_ff = cfg[3], .n_layers = cfg[4], .max_seq = cfg[5]};
    // Each layer needs 8 tensors that the parser already bounded, so this also bounds the loops below.
    if (config.n_layers > file.tensors.size() / 8) {
        return std::unexpected(GgufModelError::MissingTensor);
    }
    const std::vector<Slot> names = slots(config.n_layers);
    std::vector<Shape> want;
    try {
        want = shapes(config);
    } catch (const std::length_error&) {  // a product of claimed sizes overflows
        return std::unexpected(GgufModelError::ShapeMismatch);
    }
    for (std::size_t i = 0; i < names.size(); ++i) {
        const GgufTensorInfo* t = file.tensor(names[i].name);
        if (t == nullptr) {
            return std::unexpected(GgufModelError::MissingTensor);
        }
        if (t->dims != ggml_dims(want[i], names[i].transposed)) {
            return std::unexpected(GgufModelError::ShapeMismatch);
        }
    }
    if (file.tensors.size() != names.size()) {
        return std::unexpected(GgufModelError::UnexpectedTensor);
    }
    if (config.vocab == 0 || config.d_model == 0 || config.n_heads == 0 || config.d_ff == 0 || config.n_layers == 0 ||
        config.max_seq == 0 || config.d_model % config.n_heads != 0) {
        return std::unexpected(GgufModelError::BadConfig);  // what TinyTransformer's constructor refuses
    }
    return config;
}

}  // namespace

std::expected<TinyTransformer, GgufModelError> load_gguf_transformer(std::span<const std::uint8_t> bytes) {
    const auto file = parse_gguf(bytes);
    if (!file) {
        return std::unexpected(GgufModelError::Malformed);
    }
    const auto config = checked_config(*file);
    if (!config) {
        return std::unexpected(config.error());
    }
    const std::vector<Slot> names = slots(config->n_layers);
    // Every weight now lies inside the buffer, so constructing the model cannot over-allocate.
    auto model = [&config = *config]() -> std::expected<TinyTransformer, GgufModelError> {
        try {
            return TinyTransformer(config, 0);
        } catch (const std::invalid_argument&) {
            return std::unexpected(GgufModelError::BadConfig);
        }
    }();
    if (!model) {
        return std::unexpected(model.error());
    }
    const std::vector<Tensor*> params = GgufModelAccess::parameters(*model);
    for (std::size_t i = 0; i < names.size(); ++i) {
        auto t = read_f32_tensor(*file, bytes, names[i].name);
        if (!t) {
            return std::unexpected(GgufModelError::Malformed);
        }
        *params[i] = names[i].transposed ? ref::transpose(*t).value() : std::move(*t);
    }
    return model;
}

namespace detail {

struct QuantizedLoader {
    static std::expected<Q8Matrix, GgufError> read(const GgufFile& f, std::span<const std::uint8_t> b,
                                                   std::string_view name, const Q8Matrix* /*tag*/) {
        return read_q8_0_tensor(f, b, name);
    }
    static std::expected<Q4Matrix, GgufError> read(const GgufFile& f, std::span<const std::uint8_t> b,
                                                   std::string_view name, const Q4Matrix* /*tag*/) {
        return read_q4_0_tensor(f, b, name);
    }

    template <typename M>
    static std::expected<QuantizedTransformer<M>, GgufModelError> load(std::span<const std::uint8_t> bytes,
                                                                       GgmlType type) {
        const auto file = parse_gguf(bytes);
        if (!file) {
            return std::unexpected(GgufModelError::Malformed);
        }
        const auto config = checked_config(*file);
        if (!config) {
            return std::unexpected(config.error());
        }
        const std::vector<Slot> names = slots(config->n_layers);
        for (const Slot& slot : names) {
            if (slot.transposed && file->tensor(slot.name)->type != type) {
                return std::unexpected(GgufModelError::WrongTensorType);
            }
        }
        const auto dense = [&](std::size_t i) -> std::expected<Tensor, GgufModelError> {
            auto t = read_f32_tensor(*file, bytes, names[i].name);
            return t ? std::expected<Tensor, GgufModelError>(std::move(*t))
                     : std::unexpected(GgufModelError::Malformed);
        };
        const auto quantised = [&](std::size_t i) -> std::expected<M, GgufModelError> {
            auto q = read(*file, bytes, names[i].name, static_cast<const M*>(nullptr));
            return q ? std::expected<M, GgufModelError>(std::move(*q)) : std::unexpected(GgufModelError::Malformed);
        };
        QuantizedTransformer<M> m;
        m.config_ = *config;
        // A Malformed result below cannot happen for a buffer parse_gguf accepted; checked anyway.
        try {
            m.tok_emb_ = dense(0).value();
            m.pos_emb_ = dense(1).value();
            for (std::size_t l = 0; l < config->n_layers; ++l) {
                const std::size_t at = 2 + (8 * l);
                m.layers_.push_back(QuantizedLayer<M>{.attn_gain = dense(at).value(),
                                                      .wq = quantised(at + 1).value(),
                                                      .wk = quantised(at + 2).value(),
                                                      .wv = quantised(at + 3).value(),
                                                      .wo = quantised(at + 4).value(),
                                                      .mlp_gain = dense(at + 5).value(),
                                                      .w1 = quantised(at + 6).value(),
                                                      .w2 = quantised(at + 7).value()});
            }
            m.final_gain_ = dense(names.size() - 2).value();
            m.w_out_ = quantised(names.size() - 1).value();
        } catch (const std::bad_expected_access<GgufModelError>& e) {
            return std::unexpected(e.error());
        }
        return m;
    }
};

}  // namespace detail

std::expected<Q8Transformer, GgufModelError> load_gguf_q8_transformer(std::span<const std::uint8_t> bytes) {
    return detail::QuantizedLoader::load<Q8Matrix>(bytes, GgmlType::Q8_0);
}

std::expected<Q4Transformer, GgufModelError> load_gguf_q4_transformer(std::span<const std::uint8_t> bytes) {
    return detail::QuantizedLoader::load<Q4Matrix>(bytes, GgmlType::Q4_0);
}

}  // namespace aios::nn

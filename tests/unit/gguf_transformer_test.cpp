#include "aios/nn/gguf_transformer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/gguf.hpp"
#include "aios/nn/model_file.hpp"
#include "aios/nn/q8.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/tensor.hpp"
#include "aios/nn/transformer.hpp"

using aios::nn::GgufModelError;
using aios::nn::TinyTransformer;
using aios::nn::TransformerConfig;

namespace {

constexpr TransformerConfig kConfig{.vocab = 20, .d_model = 8, .n_heads = 2, .d_ff = 16, .n_layers = 2, .max_seq = 12};

/// Offset of the first occurrence of `needle` in the buffer.
std::size_t find(const std::vector<std::uint8_t>& bytes, std::string_view needle) {
    const auto hit = std::ranges::search(bytes, needle);
    REQUIRE(!hit.empty());
    return static_cast<std::size_t>(hit.begin() - bytes.begin());
}

/// Overwrites the first occurrence of `from` in the buffer with `to` (same length).
void patch(std::vector<std::uint8_t>& bytes, std::string_view from, std::string_view to) {
    REQUIRE(from.size() == to.size());
    std::ranges::copy(to, bytes.begin() + static_cast<std::ptrdiff_t>(find(bytes, from)));
}

/// Overwrites the low byte of the u64 value of metadata key "<arch><suffix>".
void set_config(std::vector<std::uint8_t>& bytes, std::string_view suffix, std::uint8_t old_value, std::uint8_t value) {
    const std::string key = std::string(aios::nn::kGgufTinyArchitecture) + std::string(suffix);
    const std::size_t at = find(bytes, key) + key.size() + 4;  // after the u32 value type
    REQUIRE(bytes[at] == old_value);
    bytes[at] = value;
}

}  // namespace

TEST_CASE("a GGUF export loads back as the same model, bit-exact against the native file") {
    const TinyTransformer model(kConfig, 42);
    const std::vector<std::uint8_t> gguf = aios::nn::save_gguf(model);
    const auto loaded = aios::nn::load_gguf_transformer(gguf);
    REQUIRE(loaded.has_value());
    const auto native = aios::nn::load_model(aios::nn::save_model(model));
    REQUIRE(native.has_value());

    const std::array<std::uint32_t, 6> tokens{1, 7, 19, 0, 3, 11};
    CHECK(aios::nn::bit_equal(loaded->forward(tokens),
                              native->forward(tokens)));                  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(aios::nn::save_model(*loaded) == aios::nn::save_model(model));  // every weight, bit for bit
    CHECK(aios::nn::save_gguf(*loaded) == gguf);                          // export is canonical
}

TEST_CASE("the export follows ggml conventions: names, dims fastest-first, matrices one output per row") {
    const TinyTransformer model(kConfig, 7);
    const std::vector<std::uint8_t> gguf = aios::nn::save_gguf(model);
    const auto file = aios::nn::parse_gguf(gguf);
    REQUIRE(file.has_value());
    const auto* arch = file->find("general.architecture");  // NOLINT(bugprone-unchecked-optional-access)
    REQUIRE(arch != nullptr);
    CHECK(std::get<std::string>(*arch) == std::string(aios::nn::kGgufTinyArchitecture));
    CHECK(file->tensors.size() == 4 + (8 * kConfig.n_layers));  // NOLINT(bugprone-unchecked-optional-access)

    const auto* q = file->tensor("blk.1.attn_q.weight");  // NOLINT(bugprone-unchecked-optional-access)
    REQUIRE(q != nullptr);
    CHECK(q->dims == std::vector<std::uint64_t>{kConfig.d_model, kConfig.d_model});
    const auto* up = file->tensor("blk.0.ffn_up.weight");  // NOLINT(bugprone-unchecked-optional-access)
    REQUIRE(up != nullptr);
    CHECK(up->dims == std::vector<std::uint64_t>{kConfig.d_model, kConfig.d_ff});  // in = ne0, out = ne1
    const auto* emb = file->tensor("token_embd.weight");  // NOLINT(bugprone-unchecked-optional-access)
    REQUIRE(emb != nullptr);
    CHECK(emb->dims == std::vector<std::uint64_t>{kConfig.d_model, kConfig.vocab});

    // A row of the stored matrix is one output: element (o, i) of ffn_up is w1[i][o].
    const auto stored = aios::nn::read_f32_tensor(*file, gguf, "blk.0.ffn_up.weight");
    REQUIRE(stored.has_value());
    const auto* const w1 = model.parameters()[8];  // tok, pos, then layer 0: gain, q, k, v, o, gain, w1
    CHECK(stored->data()[(3 * kConfig.d_model) + 5] ==
          w1->data()[(5 * kConfig.d_ff) + 3]);  // NOLINT(bugprone-unchecked-optional-access)
}

TEST_CASE("GGUF files that are not this architecture, or do not match it, are refused") {
    const std::vector<std::uint8_t> good = aios::nn::save_gguf(TinyTransformer(kConfig, 3));

    CHECK(aios::nn::load_gguf_transformer(std::vector<std::uint8_t>{1, 2, 3}).error() == GgufModelError::Malformed);

    std::vector<std::uint8_t> arch = good;
    patch(arch, aios::nn::kGgufTinyArchitecture, "llamaxxxx");
    CHECK(aios::nn::load_gguf_transformer(arch).error() == GgufModelError::WrongArchitecture);

    std::vector<std::uint8_t> missing = good;
    patch(missing, "blk.1.ffn_down.weight", "blk.1.ffn_dowx.weight");
    CHECK(aios::nn::load_gguf_transformer(missing).error() == GgufModelError::MissingTensor);

    std::vector<std::uint8_t> renamed = good;  // a config key the loader needs is gone
    patch(renamed, ".head_count", ".head_couxt");
    CHECK(aios::nn::load_gguf_transformer(renamed).error() == GgufModelError::BadConfig);
}

TEST_CASE("the configuration must agree with every tensor before anything is allocated") {
    TransformerConfig wide = kConfig;
    wide.d_ff = 24;
    const std::vector<std::uint8_t> other = aios::nn::save_gguf(TinyTransformer(wide, 3));
    std::vector<std::uint8_t> lying = other;  // claims d_ff 16 while the tensors hold 24
    set_config(lying, ".feed_forward_length", 24, 16);
    CHECK(aios::nn::load_gguf_transformer(lying).error() == GgufModelError::ShapeMismatch);

    std::vector<std::uint8_t> heads = aios::nn::save_gguf(TinyTransformer(kConfig, 3));  // 8 % 3 != 0
    set_config(heads, ".head_count", 2, 3);
    CHECK(aios::nn::load_gguf_transformer(heads).error() == GgufModelError::BadConfig);

    std::vector<std::uint8_t> fewer = aios::nn::save_gguf(TinyTransformer(kConfig, 3));  // claims 1 layer of 2
    set_config(fewer, ".block_count", 2, 1);
    CHECK(aios::nn::load_gguf_transformer(fewer).error() == GgufModelError::UnexpectedTensor);
}

TEST_CASE("a Q8_0 export quantises the matrices only, and loads as its dequantised weights") {
    const TinyTransformer model(
        TransformerConfig{.vocab = 32, .d_model = 32, .n_heads = 4, .d_ff = 64, .n_layers = 1, .max_seq = 8}, 11);
    const std::vector<std::uint8_t> gguf = aios::nn::save_gguf(model, aios::nn::GgufWeights::Q8_0);
    const auto file = aios::nn::parse_gguf(gguf);
    REQUIRE(file.has_value());
    for (const auto& t : file->tensors) {  // NOLINT(bugprone-unchecked-optional-access)
        const bool matrix = t.name.find("_embd") == std::string::npos && t.dims.size() == 2;
        CHECK(t.type == (matrix ? aios::nn::GgmlType::Q8_0 : aios::nn::GgmlType::F32));
    }
    CHECK(gguf.size() < aios::nn::save_gguf(model).size() / 2);

    const auto loaded = aios::nn::load_gguf_transformer(gguf);
    REQUIRE(loaded.has_value());
    // The loaded attn_q is exactly the dequantised Q8_0 tensor, transposed back to [in, out].
    const auto q8 = aios::nn::quantize_q8_0(aios::nn::ref::transpose(*model.parameters()[3]).value());
    const auto expect = aios::nn::ref::transpose(aios::nn::dequantize(q8)).value();
    CHECK(aios::nn::bit_equal(*loaded->parameters()[3], expect));  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(aios::nn::bit_equal(*loaded->parameters()[0], *model.parameters()[0]));  // NOLINT
    CHECK(aios::nn::save_gguf(*loaded, aios::nn::GgufWeights::Q8_0) == gguf);      // NOLINT: re-quantising is stable
}

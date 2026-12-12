#include "aios/nn/model_file.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/tensor.hpp"
#include "aios/nn/transformer.hpp"

using aios::nn::ModelFileError;
using aios::nn::TinyTransformer;
using aios::nn::TransformerConfig;

namespace {

constexpr TransformerConfig kConfig{.vocab = 20, .d_model = 8, .n_heads = 2, .d_ff = 16, .n_layers = 2, .max_seq = 12};

}  // namespace

TEST_CASE("a saved model loads back with bit-identical behaviour") {
    const TinyTransformer model(kConfig, 42);
    const std::vector<std::uint8_t> bytes = aios::nn::save_model(model);
    const auto loaded = aios::nn::load_model(bytes);
    REQUIRE(loaded.has_value());
    const std::array<std::uint32_t, 5> tokens{1, 7, 19, 0, 3};
    CHECK(aios::nn::bit_equal(loaded->forward(tokens), model.forward(tokens)));
    CHECK(aios::nn::save_model(*loaded) == bytes);  // serialisation is canonical
    CHECK(loaded->config().d_ff == kConfig.d_ff);
}

TEST_CASE("the file hash identifies the weights") {
    const auto a = aios::nn::save_model(TinyTransformer(kConfig, 1));
    const auto b = aios::nn::save_model(TinyTransformer(kConfig, 1));
    const auto c = aios::nn::save_model(TinyTransformer(kConfig, 2));
    CHECK(aios::nn::model_file_hash(a) == aios::nn::model_file_hash(b));
    CHECK(aios::nn::model_file_hash(a) != aios::nn::model_file_hash(c));
}

TEST_CASE("corrupt, truncated and foreign files are rejected with a reason") {
    const std::vector<std::uint8_t> good = aios::nn::save_model(TinyTransformer(kConfig, 3));

    std::vector<std::uint8_t> flipped = good;
    flipped[flipped.size() / 2] ^= 0x01U;  // one bit inside a weight
    CHECK(aios::nn::load_model(flipped).error() == ModelFileError::HashMismatch);

    const std::vector<std::uint8_t> truncated(good.begin(), good.end() - 9);
    CHECK(aios::nn::load_model(truncated).error() == ModelFileError::Truncated);
    CHECK(aios::nn::load_model(std::vector<std::uint8_t>{}).error() == ModelFileError::Truncated);

    std::vector<std::uint8_t> magic = good;
    magic[0] = 'X';
    CHECK(aios::nn::load_model(magic).error() == ModelFileError::BadMagic);

    std::vector<std::uint8_t> version = good;
    version[8] = 99;  // version field follows the 8-byte magic
    CHECK(aios::nn::load_model(version).error() == ModelFileError::UnsupportedVersion);

    std::vector<std::uint8_t> trailing = good;
    trailing.push_back(0);
    CHECK(aios::nn::load_model(trailing).error() == ModelFileError::TrailingBytes);

    std::vector<std::uint8_t> huge = good;
    huge[16 + 7] = 0x01;  // vocab (first u64 after magic, version, kind) becomes 2^56 + 20
    CHECK(aios::nn::load_model(huge).error() == ModelFileError::Truncated);
    std::vector<std::uint8_t> overflow = good;
    for (std::size_t i = 16; i < 24; ++i) {
        overflow[i] = 0xff;  // vocab = 2^64 - 1: the weight count overflows
    }
    CHECK(aios::nn::load_model(overflow).error() == ModelFileError::BadConfig);
}

TEST_CASE("a loaded model has its own weights identity, so it refuses the original's caches") {
    const TinyTransformer model(kConfig, 42);
    const auto loaded = aios::nn::load_model(aios::nn::save_model(model));
    REQUIRE(loaded.has_value());
    aios::nn::KvCache cache = model.make_cache();
    (void)model.step(cache, 1);
    CHECK_THROWS_AS((void)loaded->step(cache, 2), std::invalid_argument);
    aios::nn::KvCache own = loaded->make_cache();
    CHECK(aios::nn::bit_equal(loaded->step(own, 1),
                              model.step(*std::make_unique<aios::nn::KvCache>(model.make_cache()), 1)));
}

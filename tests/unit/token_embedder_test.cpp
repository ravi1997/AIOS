// M2.15a: an Embedder backed by the native engine's tokenizer and a learned token table.

#include "aios/services/token_embedder.hpp"

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/tensor.hpp"
#include "aios/nn/tokenizer.hpp"
#include "aios/services/vector_index.hpp"

using aios::nn::BpeTokenizer;
using aios::nn::Shape;
using aios::nn::Tensor;
using namespace aios::services;

namespace {

BpeTokenizer tokenizer() {
    const std::array<std::string_view, 3> corpus{"red apple", "red car", "blue sky"};
    return BpeTokenizer::train(corpus, 270);
}

/// Row i is (i, 1, -i/4): distinct per token, exact in float.
Tensor table(std::size_t rows, std::size_t dim = 3) {
    Tensor t(Shape{rows, dim});
    for (std::size_t r = 0; r < rows; ++r) {
        t.at(r, 0) = static_cast<float>(r);
        if (dim > 1) {
            t.at(r, 1) = 1.0F;
        }
        if (dim > 2) {
            t.at(r, 2) = -static_cast<float>(r) / 4.0F;
        }
    }
    return t;
}

}  // namespace

TEST_CASE("a token table embedder averages the rows of the text's tokens") {
    const BpeTokenizer tok = tokenizer();
    auto e = TokenTableEmbedder::create(tok, table(tok.vocab_size()));
    REQUIRE(e.has_value());
    CHECK(e->dim() == 3);

    // One byte, one token: exactly its row.
    CHECK(e->embed("a") == Embedding{97.0F, 1.0F, -97.0F / 4.0F});
    // Two byte tokens: their mean.
    const auto ids = tok.encode("ab");
    REQUIRE(ids.size() == 2);
    CHECK(e->embed("ab") == Embedding{97.5F, 1.0F, -97.5F / 4.0F});
    // No tokens: the zero vector, which cosine treats as dissimilar to everything.
    CHECK(e->embed("") == Embedding{0.0F, 0.0F, 0.0F});
}

TEST_CASE("the model hash identifies tokenizer and weights, and the output is deterministic") {
    const BpeTokenizer tok = tokenizer();
    auto a = TokenTableEmbedder::create(tok, table(tok.vocab_size()));
    auto b = TokenTableEmbedder::create(tok, table(tok.vocab_size()));
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    CHECK(a->model_hash() == b->model_hash());
    CHECK(a->embed("red apple") == b->embed("red apple"));

    Tensor changed = table(tok.vocab_size());
    changed.at(5, 1) = 2.0F;
    auto c = TokenTableEmbedder::create(tok, changed);
    REQUIRE(c.has_value());
    CHECK(c->model_hash() != a->model_hash());
    CHECK(a->model_hash() != HashingEmbedder{3}.model_hash());
}

TEST_CASE("a table that cannot cover the vocabulary is refused") {
    const BpeTokenizer tok = tokenizer();
    CHECK(TokenTableEmbedder::create(tok, table(tok.vocab_size() - 1)).error() == EmbedderError::TableTooSmall);
    CHECK(TokenTableEmbedder::create(tok, Tensor(Shape{tok.vocab_size()})).error() == EmbedderError::NotAMatrix);
    CHECK(TokenTableEmbedder::create(tok, Tensor(Shape{tok.vocab_size(), 0})).error() == EmbedderError::NotAMatrix);
}

TEST_CASE("a vector index over the learned embedder ranks the same text first") {
    const BpeTokenizer tok = tokenizer();
    auto e = TokenTableEmbedder::create(tok, table(tok.vocab_size(), 2));
    REQUIRE(e.has_value());
    VectorIndex index{*e};
    Claim near{};
    near.id = ClaimId{1};
    near.predicate = "colour";
    near.object = "red";
    Claim far = near;
    far.id = ClaimId{2};
    far.object = "~~~~";
    index.add(near);
    index.add(far);
    const auto hits = index.search("colour red", 1);
    REQUIRE(hits.size() == 1);
    CHECK(hits[0].id == ClaimId{1});
}

#include "aios/services/token_embedder.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <string>
#include <utility>

namespace aios::services {

namespace {

void put_u64(core::Sha256& h, std::uint64_t v) {
    std::array<std::uint8_t, 8> b{};
    for (std::size_t i = 0; i < b.size(); ++i) {
        b.at(i) = static_cast<std::uint8_t>(v >> (8U * i));
    }
    h.update(b);
}

}  // namespace

std::expected<TokenTableEmbedder, EmbedderError> TokenTableEmbedder::create(nn::BpeTokenizer tokenizer,
                                                                            nn::Tensor table) {
    const nn::Shape& s = table.shape();
    if (s.rank() != 2 || s[0] == 0 || s[1] == 0) {
        return std::unexpected(EmbedderError::NotAMatrix);
    }
    if (s[0] < tokenizer.vocab_size()) {
        return std::unexpected(EmbedderError::TableTooSmall);
    }
    return TokenTableEmbedder{std::move(tokenizer), std::move(table)};
}

TokenTableEmbedder::TokenTableEmbedder(nn::BpeTokenizer tokenizer, nn::Tensor table)
    : tokenizer_(std::move(tokenizer)), table_(std::move(table)) {
    core::Sha256 h;
    h.update("aios.token-table-embedder.v1");
    put_u64(h, tokenizer_.hash());
    put_u64(h, table_.shape()[0]);
    put_u64(h, table_.shape()[1]);
    for (const float w : table_.data()) {
        put_u64(h, std::bit_cast<std::uint32_t>(w));
    }
    hash_ = h.finish();
}

Embedding TokenTableEmbedder::embed(std::string_view text) const {
    const std::size_t d = dim();
    Embedding sum(d, 0.0F);
    const auto ids = tokenizer_.encode(text);
    for (const std::uint32_t id : ids) {  // token order: a fixed reduction order
        for (std::size_t j = 0; j < d; ++j) {
            sum[j] += table_.at(id, j);
        }
    }
    if (!ids.empty()) {
        const auto n = static_cast<float>(ids.size());
        for (float& x : sum) {
            x /= n;
        }
    }
    return sum;
}

}  // namespace aios::services

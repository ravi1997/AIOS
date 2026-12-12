#include "aios/nn/tokenizer.hpp"

#include <limits>

namespace aios::nn {
namespace {

/// Splits before every space: "ab cd  e" -> "ab", " cd", " ", " e".
std::vector<std::string_view> split_words(std::string_view text) {
    std::vector<std::string_view> words;
    std::size_t start = 0;
    for (std::size_t i = 1; i <= text.size(); ++i) {
        if (i == text.size() || text[i] == ' ') {
            if (i > start) {
                words.push_back(text.substr(start, i - start));
            }
            start = i;
        }
    }
    return words;
}

/// Replaces every non-overlapping occurrence of pair, left to right, with id.
void apply_merge(std::vector<std::uint32_t>& seq, BpeTokenizer::Pair pair, std::uint32_t id) {
    std::size_t out = 0;
    for (std::size_t i = 0; i < seq.size(); ++i) {
        if (i + 1 < seq.size() && seq[i] == pair.first && seq[i + 1] == pair.second) {
            seq[out++] = id;
            ++i;
        } else {
            seq[out++] = seq[i];
        }
    }
    seq.resize(out);
}

}  // namespace

BpeTokenizer::BpeTokenizer() {
    tokens_.reserve(256);
    for (unsigned b = 0; b < 256; ++b) {
        tokens_.emplace_back(1, static_cast<char>(b));
    }
}

BpeTokenizer BpeTokenizer::train(std::span<const std::string_view> corpus, std::size_t vocab_size) {
    BpeTokenizer t;
    std::map<std::string, std::uint64_t> word_counts;
    for (const std::string_view text : corpus) {
        for (const std::string_view w : split_words(text)) {
            ++word_counts[std::string(w)];
        }
    }
    std::vector<std::pair<std::vector<std::uint32_t>, std::uint64_t>> words;
    for (const auto& [w, n] : word_counts) {
        std::vector<std::uint32_t> seq;
        for (const char c : w) {
            seq.push_back(static_cast<unsigned char>(c));
        }
        words.emplace_back(std::move(seq), n);
    }
    while (t.tokens_.size() < vocab_size) {
        std::map<Pair, std::uint64_t> pair_counts;
        for (const auto& [seq, n] : words) {
            for (std::size_t i = 0; i + 1 < seq.size(); ++i) {
                pair_counts[{seq[i], seq[i + 1]}] += n;
            }
        }
        Pair best{};
        std::uint64_t best_count = 1;  // a merge must occur at least twice
        for (const auto& [pair, n] : pair_counts) {
            if (n > best_count) {  // ascending map order: strict > keeps the smaller pair on ties
                best = pair;
                best_count = n;
            }
        }
        if (best_count < 2) {
            break;
        }
        const auto id = static_cast<std::uint32_t>(t.tokens_.size());
        t.tokens_.push_back(t.tokens_.at(best.first) + t.tokens_.at(best.second));
        t.rank_.emplace(best, static_cast<std::uint32_t>(t.merges_.size()));
        t.merges_.push_back(best);
        for (auto& [seq, n] : words) {
            apply_merge(seq, best, id);
        }
    }
    return t;
}

void BpeTokenizer::encode_word(std::string_view word, std::vector<std::uint32_t>& out) const {
    std::vector<std::uint32_t> seq;
    seq.reserve(word.size());
    for (const char c : word) {
        seq.push_back(static_cast<unsigned char>(c));
    }
    while (seq.size() > 1) {
        // The earliest-learned merge present in the word goes first, exactly as in training.
        std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
        for (std::size_t i = 0; i + 1 < seq.size(); ++i) {
            const auto it = rank_.find({seq[i], seq[i + 1]});
            if (it != rank_.end() && it->second < best_rank) {
                best_rank = it->second;
            }
        }
        if (best_rank == std::numeric_limits<std::uint32_t>::max()) {
            break;
        }
        apply_merge(seq, merges_.at(best_rank), best_rank + 256);
    }
    out.insert(out.end(), seq.begin(), seq.end());
}

std::vector<std::uint32_t> BpeTokenizer::encode(std::string_view text) const {
    std::vector<std::uint32_t> ids;
    for (const std::string_view w : split_words(text)) {
        encode_word(w, ids);
    }
    return ids;
}

std::string BpeTokenizer::decode(std::span<const std::uint32_t> ids) const {
    std::string s;
    for (const std::uint32_t id : ids) {
        s += tokens_.at(id);
    }
    return s;
}

std::uint64_t BpeTokenizer::hash() const noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const auto& [a, b] : merges_) {
        for (std::uint32_t v : {a, b}) {
            for (int i = 0; i < 4; ++i) {
                h ^= v & 0xffU;
                h *= 0x100000001b3ULL;
                v >>= 8U;
            }
        }
    }
    return h;
}

}  // namespace aios::nn

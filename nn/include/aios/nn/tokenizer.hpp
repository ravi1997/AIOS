#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace aios::nn {

/// Byte-level byte-pair-encoding tokenizer (roadmap M5.15). Ids 0..255 are raw bytes, so any byte string
/// round-trips; ids from 256 are merges in the order they were learned. Training is deterministic:
/// the most frequent adjacent pair wins, ties go to the smaller (left, right) pair, and words are
/// counted in an ordered map, so the same corpus always gives the same vocabulary.
class BpeTokenizer {
public:
    using Pair = std::pair<std::uint32_t, std::uint32_t>;

    /// Learns merges until vocab_size ids exist or no adjacent pair occurs at least twice.
    /// Text is split into words before each space, so a word carries its leading space ("a b" -> "a", " b").
    [[nodiscard]] static BpeTokenizer train(std::span<const std::string_view> corpus, std::size_t vocab_size);

    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const;
    /// Throws std::out_of_range for an id outside the vocabulary.
    [[nodiscard]] std::string decode(std::span<const std::uint32_t> ids) const;

    [[nodiscard]] std::size_t vocab_size() const noexcept { return tokens_.size(); }
    [[nodiscard]] std::span<const Pair> merges() const noexcept { return merges_; }
    [[nodiscard]] const std::string& token_bytes(std::uint32_t id) const { return tokens_.at(id); }
    /// FNV-1a over the merge list; identifies the vocabulary.
    [[nodiscard]] std::uint64_t hash() const noexcept;

private:
    BpeTokenizer();
    void encode_word(std::string_view word, std::vector<std::uint32_t>& out) const;

    std::vector<std::string> tokens_;
    std::vector<Pair> merges_;
    std::map<Pair, std::uint32_t> rank_;  ///< pair -> index in merges_
};

}  // namespace aios::nn

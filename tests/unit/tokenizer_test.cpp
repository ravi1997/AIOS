#include "aios/nn/tokenizer.hpp"

#include <array>
#include <string>
#include <string_view>
#include <utility>

#include <doctest/doctest.h>

using namespace aios::nn;

namespace {

constexpr std::array<std::string_view, 6> kCorpus{
    "find my notes about the kernel", "organize my photos by date",
    "what is the system status",      "why did you do that",
    "cancel the running job",         "find the notes about the photos",
};

}  // namespace

TEST_CASE("an untrained tokenizer is byte level and round-trips anything") {
    const BpeTokenizer t = BpeTokenizer::train({}, 256);
    CHECK(t.vocab_size() == 256);
    const std::string bytes("a\0\xff\xc3\xa9 z", 6);
    const auto ids = t.encode(bytes);
    CHECK(ids.size() == bytes.size());
    CHECK(t.decode(ids) == bytes);
}

TEST_CASE("merges pick the most frequent pair, ties broken by the smaller pair") {
    const std::array<std::string_view, 1> corpus{"low low lower"};
    const BpeTokenizer t = BpeTokenizer::train(corpus, 259);
    REQUIRE(t.merges().size() == 3);
    // (l,o) and (o,w) both occur 3 times; (l,o) is the smaller pair.
    CHECK(t.merges()[0] == std::pair<std::uint32_t, std::uint32_t>{'l', 'o'});
    CHECK(t.merges()[1] == std::pair<std::uint32_t, std::uint32_t>{256, 'w'});
    CHECK(t.merges()[2] == std::pair<std::uint32_t, std::uint32_t>{' ', 257});
    CHECK(t.token_bytes(258) == " low");
    CHECK(t.encode("low low") == std::vector<std::uint32_t>{257, 258});
}

TEST_CASE("training stops when no pair repeats") {
    const std::array<std::string_view, 1> corpus{"abc"};
    CHECK(BpeTokenizer::train(corpus, 1000).vocab_size() == 256);
}

TEST_CASE("a trained tokenizer compresses its corpus and still round-trips") {
    const BpeTokenizer t = BpeTokenizer::train(kCorpus, 300);
    CHECK(t.vocab_size() > 256);
    CHECK(t.vocab_size() <= 300);
    for (const std::string_view text : kCorpus) {
        const auto ids = t.encode(text);
        CHECK(ids.size() < text.size());
        CHECK(t.decode(ids) == text);
    }
    const std::string unseen = "zebra \xe2\x9c\x93 notes!";
    CHECK(t.decode(t.encode(unseen)) == unseen);
}

TEST_CASE("training is deterministic: the vocabulary hash is pinned") {
    const BpeTokenizer a = BpeTokenizer::train(kCorpus, 300);
    const BpeTokenizer b = BpeTokenizer::train(kCorpus, 300);
    CHECK(a.hash() == b.hash());
    CHECK(a.hash() != BpeTokenizer::train(kCorpus, 260).hash());
    CHECK(a.hash() == 0x7eb37fe67e06035cULL);  // golden
}

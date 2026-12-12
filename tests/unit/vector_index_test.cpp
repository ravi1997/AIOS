#include "aios/services/vector_index.hpp"

#include <string>
#include <vector>

#include <doctest/doctest.h>

using namespace aios::core;
using namespace aios::services;

namespace {

Claim claim(std::uint64_t id, std::string predicate, std::string object, Instant at = 1) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{1};
    c.predicate = std::move(predicate);
    c.object = std::move(object);
    c.recorded_at = at;
    return c;
}

std::vector<std::uint64_t> ids(const std::vector<VectorHit>& hits) {
    std::vector<std::uint64_t> out;
    for (const auto& h : hits) {
        out.push_back(h.id.v);
    }
    return out;
}

}  // namespace

TEST_CASE("the hashing embedder is deterministic, case-insensitive and has a stable model hash") {
    const HashingEmbedder e{64};
    CHECK(e.dim() == 64);
    CHECK(e.embed("Quarterly Report") == e.embed("quarterly report"));
    CHECK(e.embed("quarterly report").size() == 64);
    CHECK(e.embed("quarterly report") != e.embed("holiday photos"));
    CHECK(e.model_hash() == HashingEmbedder{64}.model_hash());
    CHECK(e.model_hash() != HashingEmbedder{128}.model_hash());
}

TEST_CASE("cosine similarity of the embedder ranks shared words first") {
    const HashingEmbedder e{256};
    VectorIndex index{e};
    index.add(claim(1, "topic", "holiday photos from the beach"));
    index.add(claim(2, "topic", "quarterly sales report"));
    index.add(claim(3, "topic", "sales forecast for next quarter"));

    const auto hits = index.search("sales report", 2);
    CHECK(ids(hits) == std::vector<std::uint64_t>{2, 3});
    CHECK(hits[0].score > hits[1].score);
}

TEST_CASE("search honours a filter and breaks score ties by claim id") {
    const HashingEmbedder e{64};
    VectorIndex index{e};
    index.add(claim(5, "tag", "alpha"));
    index.add(claim(3, "tag", "alpha"));
    index.add(claim(4, "tag", "alpha"));

    CHECK(ids(index.search("alpha", 3)) == std::vector<std::uint64_t>{3, 4, 5});
    CHECK(ids(index.search("alpha", 3, [](ClaimId id) { return id.v != 4; })) == std::vector<std::uint64_t>{3, 5});
}

TEST_CASE("the index is derived data: rebuilding from the log gives identical results") {
    const HashingEmbedder e{128};
    ClaimLog log;
    REQUIRE(log.append(claim(1, "about", "network driver bug", 1)).has_value());
    REQUIRE(log.append(claim(2, "about", "scheduler latency", 2)).has_value());
    REQUIRE(log.append(claim(3, "about", "driver for the network card", 3)).has_value());

    VectorIndex a{e};
    a.sync(log);
    VectorIndex b{e};
    b.sync(log);
    b.sync(log);  // idempotent
    CHECK(a.size() == 3);
    CHECK(b.size() == 3);
    const auto ha = a.search("network driver", 3);
    const auto hb = b.search("network driver", 3);
    CHECK(ids(ha) == ids(hb));
    for (std::size_t i = 0; i < ha.size(); ++i) {
        CHECK(ha[i].score == hb[i].score);  // bit-exact
    }
}

TEST_CASE("an empty query or index returns nothing") {
    const HashingEmbedder e{32};
    VectorIndex index{e};
    CHECK(index.search("anything", 5).empty());
    index.add(claim(1, "p", "word"));
    CHECK(index.search("", 5).empty());
    CHECK(index.search("word", 0).empty());
}

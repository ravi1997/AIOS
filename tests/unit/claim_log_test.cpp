#include "aios/services/claim_log.hpp"

#include <algorithm>
#include <vector>

#include <doctest/doctest.h>

using namespace aios::core;
using namespace aios::services;

namespace {

Claim make(std::uint64_t id, std::uint64_t subject, std::string predicate, std::string object, Instant valid_from,
           Instant recorded_at) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{subject};
    c.predicate = std::move(predicate);
    c.object = std::move(object);
    c.valid_from = valid_from;
    c.recorded_at = recorded_at;
    return c;
}

std::vector<std::uint64_t> ids(const std::vector<Claim>& claims) {
    std::vector<std::uint64_t> out;
    out.reserve(claims.size());
    std::ranges::transform(claims, std::back_inserter(out), [](const Claim& c) { return c.id.v; });
    return out;
}

}  // namespace

TEST_CASE("an appended claim is visible once it is recorded and valid") {
    ClaimLog log;
    REQUIRE(log.append(make(1, 10, "located_in", "kitchen", 100, 200)).has_value());

    CHECK(ids(log.query({}, AsOf{.valid_at = 150, .known_at = 200})) == std::vector<std::uint64_t>{1});
    CHECK(log.query({}, AsOf{.valid_at = 150, .known_at = 199}).empty());  // not yet learned
    CHECK(log.query({}, AsOf{.valid_at = 99, .known_at = 300}).empty());   // not yet true
    CHECK(log.size() == 1);
}

TEST_CASE("valid_to closes the valid-time interval (half-open)") {
    ClaimLog log;
    Claim c = make(1, 10, "state", "on", 100, 100);
    c.valid_to = 200;
    REQUIRE(log.append(c).has_value());
    CHECK(log.query({}, AsOf{.valid_at = 199, .known_at = 1000}).size() == 1);
    CHECK(log.query({}, AsOf{.valid_at = 200, .known_at = 1000}).empty());
}

TEST_CASE("supersession hides the old claim only from the moment the correction was recorded") {
    ClaimLog log;
    REQUIRE(log.append(make(1, 10, "colour", "red", 0, 100)).has_value());
    Claim fix = make(2, 10, "colour", "blue", 0, 300);
    fix.supersedes = ClaimId{1};
    REQUIRE(log.append(fix).has_value());

    // What did the system believe at record time 200? Red.
    CHECK(ids(log.query({}, AsOf{.valid_at = 50, .known_at = 200})) == std::vector<std::uint64_t>{1});
    // And now? Blue, and red is no longer believed.
    CHECK(ids(log.query({}, AsOf{.valid_at = 50, .known_at = 300})) == std::vector<std::uint64_t>{2});
    CHECK(log.superseded_by(ClaimId{1}, 300) == ClaimId{2});
    CHECK_FALSE(log.superseded_by(ClaimId{1}, 299).has_value());
    // Nothing is deleted.
    CHECK(log.find(ClaimId{1}) != nullptr);
    CHECK(ids(log.history(ObjectId{10})) == std::vector<std::uint64_t>{1, 2});
}

TEST_CASE("query filters by subject, predicate and object") {
    ClaimLog log;
    REQUIRE(log.append(make(1, 10, "colour", "red", 0, 1)).has_value());
    REQUIRE(log.append(make(2, 11, "colour", "red", 0, 2)).has_value());
    REQUIRE(log.append(make(3, 10, "size", "big", 0, 3)).has_value());
    const AsOf now{.valid_at = 5, .known_at = 5};

    CHECK(ids(log.query({.subject = ObjectId{10}}, now)) == std::vector<std::uint64_t>{1, 3});
    CHECK(ids(log.query({.predicate = "colour"}, now)) == std::vector<std::uint64_t>{1, 2});
    CHECK(ids(log.query({.subject = ObjectId{10}, .predicate = "colour"}, now)) == std::vector<std::uint64_t>{1});
    CHECK(ids(log.query({.object = "big"}, now)) == std::vector<std::uint64_t>{3});
}

TEST_CASE("the log rejects appends that would break its invariants") {
    ClaimLog log;
    REQUIRE(log.append(make(1, 10, "p", "o", 0, 100)).has_value());

    SUBCASE("duplicate id") {
        CHECK(log.append(make(1, 10, "p", "x", 0, 200)).error() == ClaimLog::Error::DuplicateId);
    }
    SUBCASE("record time going backwards") {
        CHECK(log.append(make(2, 10, "p", "x", 0, 99)).error() == ClaimLog::Error::RecordedOutOfOrder);
    }
    SUBCASE("superseding an unknown claim") {
        Claim c = make(2, 10, "p", "x", 0, 200);
        c.supersedes = ClaimId{42};
        CHECK(log.append(c).error() == ClaimLog::Error::UnknownSuperseded);
    }
    SUBCASE("superseding a claim twice forks history") {
        Claim a = make(2, 10, "p", "x", 0, 200);
        a.supersedes = ClaimId{1};
        REQUIRE(log.append(a).has_value());
        Claim b = make(3, 10, "p", "y", 0, 300);
        b.supersedes = ClaimId{1};
        CHECK(log.append(b).error() == ClaimLog::Error::AlreadySuperseded);
    }
    SUBCASE("invalid valid-time interval") {
        Claim c = make(2, 10, "p", "x", 50, 200);
        c.valid_to = 40;
        CHECK(log.append(c).error() == ClaimLog::Error::InvalidInterval);
    }
    CHECK(log.size() >= 1);
}

TEST_CASE("a superseding claim with an empty valid interval acts as a retraction") {
    ClaimLog log;
    REQUIRE(log.append(make(1, 10, "p", "o", 0, 100)).has_value());
    Claim r = make(2, 10, "p", "o", 0, 200);
    r.valid_to = 0;  // [0, 0) is never valid
    r.supersedes = ClaimId{1};
    REQUIRE(log.append(r).has_value());
    CHECK(log.query({}, AsOf{.valid_at = 0, .known_at = 200}).empty());
    CHECK(log.query({}, AsOf{.valid_at = 0, .known_at = 150}).size() == 1);
}

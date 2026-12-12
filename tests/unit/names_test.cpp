// M3.1b: object names are Claims in a bitemporal log, not mutable directory entries.

#include "aios/sim/names.hpp"

#include <cstdint>
#include <string>
#include <string_view>

#include <doctest/doctest.h>

using namespace aios;
using core::ObjectId;
using core::PrincipalId;
using services::AsOf;
using sim::NameIndex;

namespace {
constexpr PrincipalId kUser{1};
constexpr AsOf now(core::Instant t) {
    return AsOf{t, t};
}
}  // namespace

TEST_CASE("binding a name records a Claim and resolves both ways") {
    NameIndex names;
    REQUIRE(names.bind(ObjectId{7}, "reports/q3", kUser, 10).has_value());
    CHECK(names.resolve("reports/q3", now(10)) == ObjectId{7});
    CHECK(names.name_of(ObjectId{7}, now(10)) == "reports/q3");
    CHECK_FALSE(names.resolve("reports/q3", now(9)).has_value());  // not yet named at t=9

    const auto& claims = names.log().claims();
    REQUIRE(claims.size() == 1);
    CHECK(claims[0].subject == ObjectId{7});
    CHECK(claims[0].predicate == "name");
    CHECK(claims[0].object == "reports/q3");
    CHECK(claims[0].owner == kUser);
    CHECK(claims[0].status == core::EpistemicStatus::UserAsserted);
}

TEST_CASE("a name belongs to one object at a time") {
    NameIndex names;
    REQUIRE(names.bind(ObjectId{1}, "notes", kUser, 1).has_value());
    CHECK(names.bind(ObjectId{2}, "notes", kUser, 2).error() == NameIndex::Error::NameTaken);
    CHECK(names.bind(ObjectId{2}, "", kUser, 2).error() == NameIndex::Error::EmptyName);
}

TEST_CASE("a rename keeps the old name in history and frees it") {
    NameIndex names;
    REQUIRE(names.bind(ObjectId{1}, "draft", kUser, 1).has_value());
    REQUIRE(names.bind(ObjectId{1}, "final", kUser, 5).has_value());
    CHECK(names.name_of(ObjectId{1}, now(5)) == "final");
    CHECK_FALSE(names.resolve("draft", now(5)).has_value());
    // What we know now about the world at t=3: it was called "draft".
    CHECK(names.name_of(ObjectId{1}, AsOf{3, 5}) == "draft");
    // What we believed at t=3 about t=3 is unchanged by the later rename.
    CHECK(names.name_of(ObjectId{1}, now(3)) == "draft");
    // The old name is free again.
    CHECK(names.bind(ObjectId{2}, "draft", kUser, 6).has_value());
    CHECK(names.resolve("draft", now(6)) == ObjectId{2});
}

TEST_CASE("rebinding the same name is a no-op") {
    NameIndex names;
    const auto a = names.bind(ObjectId{1}, "x", kUser, 1);
    const auto b = names.bind(ObjectId{1}, "x", kUser, 2);
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    CHECK(*a == *b);
    CHECK(names.log().size() == 1);
}

TEST_CASE("unbind retracts the name without erasing the record") {
    NameIndex names;
    REQUIRE(names.bind(ObjectId{1}, "tmp", kUser, 1).has_value());
    REQUIRE(names.unbind(ObjectId{1}, kUser, 4).has_value());
    CHECK_FALSE(names.name_of(ObjectId{1}, now(4)).has_value());
    CHECK(names.name_of(ObjectId{1}, AsOf{2, 4}) == "tmp");
    CHECK(names.log().size() == 2);  // the binding and its retraction
    CHECK(names.unbind(ObjectId{1}, kUser, 5).error() == NameIndex::Error::NotNamed);
}

TEST_CASE("time never runs backwards") {
    NameIndex names;
    REQUIRE(names.bind(ObjectId{1}, "a", kUser, 5).has_value());
    CHECK(names.bind(ObjectId{2}, "b", kUser, 4).error() == NameIndex::Error::OutOfOrder);
    CHECK_FALSE(names.resolve("b", now(5)).has_value());
}

TEST_CASE("a short name given as a view into the log stays valid across the rename") {
    NameIndex names;
    REQUIRE(names.bind(ObjectId{1}, "abcdef", kUser, 1).has_value());
    for (int i = 0; i < 7;
         ++i) {  // 8 Claims fill a capacity of 8: the next append reallocates and moves inline strings
        REQUIRE(
            names.bind(ObjectId{static_cast<std::uint64_t>(10 + i)}, "n" + std::to_string(i), kUser, 1).has_value());
    }
    const std::string_view prefix = std::string_view(names.log().claims()[0].object).substr(0, 3);
    REQUIRE(names.bind(ObjectId{1}, prefix, kUser, 2).has_value());
    CHECK(names.resolve("abc", now(2)) == ObjectId{1});
    CHECK(names.name_of(ObjectId{1}, now(2)) == "abc");
}

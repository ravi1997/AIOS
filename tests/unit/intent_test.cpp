// M4.1: an intent is recorded as an immutable UserAsserted Claim.

#include "aios/core/intent.hpp"

#include <string>
#include <type_traits>

#include <doctest/doctest.h>

using namespace aios::core;

static_assert(!std::is_copy_constructible_v<IntentLog>, "an intent log cannot be forked");
static_assert(std::is_same_v<decltype(std::declval<const IntentLog&>().find(ClaimId{1})), const Claim*>,
              "recorded intents are read-only");

TEST_CASE("an intent becomes a UserAsserted intent Claim owned by the user who stated it") {
    IntentLog log;
    const auto id = log.record(PrincipalId{7}, ObjectId{3}, "archive", 100);
    REQUIRE(id.has_value());
    const Claim* c = log.find(*id);
    REQUIRE(c != nullptr);
    CHECK(c->id == *id);
    CHECK(c->subject == ObjectId{3});
    CHECK(c->predicate == "intent");
    CHECK(c->object == "archive");
    CHECK(c->status == EpistemicStatus::UserAsserted);
    CHECK(c->owner == PrincipalId{7});
    CHECK(c->valid_from == 100);
    CHECK(c->recorded_at == 100);
    CHECK_FALSE(c->label.tainted());
    CHECK_FALSE(c->confidence.has_value());
    CHECK_FALSE(c->supersedes.has_value());
}

TEST_CASE("intent ids are unique and increasing, and earlier intents stay readable") {
    IntentLog log;
    const auto a = log.record(PrincipalId{1}, ObjectId{1}, "read", 1);
    const Claim* first = log.find(*a);
    for (int i = 0; i < 100; ++i) {
        REQUIRE(log.record(PrincipalId{1}, ObjectId{2}, "read", 2).has_value());
    }
    const auto b = log.record(PrincipalId{1}, ObjectId{1}, "delete", 3);
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    CHECK(a->v < b->v);
    CHECK(log.find(*a) == first);  // a record never moves or changes
    CHECK(first->object == "read");
    CHECK(log.size() == 102);
}

TEST_CASE("an empty verb or a principal of zero is refused") {
    IntentLog log;
    CHECK(log.record(PrincipalId{1}, ObjectId{1}, "", 1).error() == IntentError::EmptyVerb);
    CHECK(log.record(PrincipalId{1}, ObjectId{1}, "a b", 1).error() == IntentError::EmptyVerb);
    CHECK(log.record(PrincipalId{0}, ObjectId{1}, "read", 1).error() == IntentError::NoPrincipal);
    CHECK(log.size() == 0);
}

TEST_CASE("recording time never goes backwards") {
    IntentLog log;
    REQUIRE(log.record(PrincipalId{1}, ObjectId{1}, "read", 50).has_value());
    CHECK(log.record(PrincipalId{1}, ObjectId{1}, "read", 49).error() == IntentError::TimeWentBackwards);
    CHECK(log.record(PrincipalId{1}, ObjectId{1}, "read", 50).has_value());
}

TEST_CASE("an unknown id finds nothing") {
    IntentLog log;
    CHECK(log.find(ClaimId{1}) == nullptr);
    CHECK(log.find(ClaimId{0}) == nullptr);
}

TEST_CASE("a destination is a UserAsserted Claim pointing at its intent, by the intent's owner") {
    IntentLog log;
    const auto move = log.record(PrincipalId{7}, ObjectId{3}, "move", 10);
    REQUIRE(move.has_value());
    const auto dest = log.record_destination(PrincipalId{7}, *move, ObjectId{9}, 11);
    REQUIRE(dest.has_value());
    const Claim* c = log.find(*dest);
    REQUIRE(c != nullptr);
    CHECK(c->subject == ObjectId{9});
    CHECK(c->predicate == "intent.destination");
    CHECK(c->object == std::to_string(move->v));
    CHECK(c->status == EpistemicStatus::UserAsserted);
    CHECK(c->owner == PrincipalId{7});
    CHECK(c->recorded_at == 11);
}

TEST_CASE("a destination for an unknown intent, another user's intent, or back in time is refused") {
    IntentLog log;
    const auto move = log.record(PrincipalId{7}, ObjectId{3}, "move", 10);
    REQUIRE(move.has_value());
    CHECK(log.record_destination(PrincipalId{7}, ClaimId{99}, ObjectId{9}, 11).error() == IntentError::UnknownIntent);
    CHECK(log.record_destination(PrincipalId{8}, *move, ObjectId{9}, 11).error() == IntentError::NotOwner);
    CHECK(log.record_destination(PrincipalId{7}, *move, ObjectId{9}, 9).error() == IntentError::TimeWentBackwards);
    // A destination is not an intent: it cannot itself have a destination.
    const auto dest = log.record_destination(PrincipalId{7}, *move, ObjectId{9}, 11);
    REQUIRE(dest.has_value());
    CHECK(log.record_destination(PrincipalId{7}, *dest, ObjectId{5}, 12).error() == IntentError::UnknownIntent);
    CHECK(log.size() == 2);
}

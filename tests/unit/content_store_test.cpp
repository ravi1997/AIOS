// M1.5c2b1: content-addressed store behind fixed-size effect payload references.

#include <string>
#include <type_traits>

#include <doctest/doctest.h>

#include "aios/core/content.hpp"

using namespace aios::core;

static_assert(std::is_trivially_copyable_v<ContentRef>);
static_assert(sizeof(ContentRef) <= 48);

TEST_CASE("a reference names content by its SHA-256 and size") {
    const auto ref = ContentRef::of("hello");
    CHECK(ref.digest == Sha256::hash("hello"));
    CHECK(ref.size == 5);
    CHECK(ref == ContentRef::of("hello"));
    CHECK(ref != ContentRef::of("hello!"));
    CHECK(ContentRef::of("").size == 0);
}

TEST_CASE("put returns the content's reference and get returns the same bytes") {
    ContentStore store;
    const std::string big(100'000, 'x');  // no size cap: the reference is fixed-size, the content is not
    const auto ref = store.put(big);
    CHECK(ref == ContentRef::of(big));
    REQUIRE(store.get(ref).has_value());
    CHECK(*store.get(ref) == big);
    CHECK(store.contains(ref));
}

TEST_CASE("identical content is stored once") {
    ContentStore store;
    const auto a = store.put("same");
    const auto b = store.put("same");
    CHECK(a == b);
    CHECK(store.size() == 1);
    (void)store.put("other");
    CHECK(store.size() == 2);
}

TEST_CASE("an unknown reference is NotFound, and so is one whose size does not match") {
    ContentStore store;
    CHECK(store.get(ContentRef::of("missing")).error() == ContentError::NotFound);
    const auto ref = store.put("abc");
    ContentRef wrong = ref;
    wrong.size = 4;
    CHECK(store.get(wrong).error() == ContentError::NotFound);
    CHECK_FALSE(store.contains(wrong));
}

TEST_CASE("a reference survives copying the store's content out") {
    ContentStore store;
    const auto ref = store.put("payload");
    const std::string copy{*store.get(ref)};
    CHECK(ContentRef::of(copy) == ref);  // content always re-hashes to its reference
}

// M1.5c2b3a: reference counts and forgetting.

TEST_CASE("every put is a hold, and content stays until its last hold is released") {
    ContentStore store;
    const auto ref = store.put("shared");
    (void)store.put("shared");  // a second holder of the same bytes
    CHECK(store.holds(ref) == 2);
    CHECK(store.size() == 1);

    REQUIRE(store.release(ref).has_value());
    CHECK(store.contains(ref));  // the other holder still needs it
    CHECK(store.holds(ref) == 1);

    const auto dropped = store.release(ref);
    REQUIRE(dropped.has_value());
    CHECK(*dropped == ContentStore::Released::Dropped);
    CHECK_FALSE(store.contains(ref));
    CHECK(store.holds(ref) == 0);
    CHECK(store.get(ref).error() == ContentError::NotFound);
    CHECK(store.size() == 0);
}

TEST_CASE("releasing a hold that still has company reports Kept") {
    ContentStore store;
    const auto ref = store.put("x");
    (void)store.put("x");
    CHECK(store.release(ref).value() == ContentStore::Released::Kept);
}

TEST_CASE("releasing unknown or already-dropped content is NotFound, never a negative count") {
    ContentStore store;
    CHECK(store.release(ContentRef::of("never")).error() == ContentError::NotFound);
    const auto ref = store.put("once");
    REQUIRE(store.release(ref).has_value());
    CHECK(store.release(ref).error() == ContentError::NotFound);
    // Putting the same bytes again starts a fresh single hold.
    (void)store.put("once");
    CHECK(store.holds(ref) == 1);
}

TEST_CASE("one holder forgetting its content does not break another holder's reference") {
    ContentStore store;
    const auto mine = store.put("same words");
    const auto theirs = store.put("same words");
    REQUIRE(mine == theirs);
    REQUIRE(store.release(mine).has_value());
    REQUIRE(store.get(theirs).has_value());
    CHECK(*store.get(theirs) == "same words");
}

TEST_CASE("bytes in use total the distinct content held, each counted once") {
    ContentStore store;
    CHECK(store.bytes() == 0);
    const auto a = store.put("abcd");
    (void)store.put("abcd");
    (void)store.put("xy");
    CHECK(store.bytes() == 6);
    REQUIRE(store.release(a).has_value());
    CHECK(store.bytes() == 6);
    REQUIRE(store.release(a).has_value());
    CHECK(store.bytes() == 2);
}

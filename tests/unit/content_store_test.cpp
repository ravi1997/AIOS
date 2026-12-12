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

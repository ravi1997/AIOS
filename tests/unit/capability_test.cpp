#include "aios/core/capability.hpp"

#include <doctest/doctest.h>

using namespace aios::core;

TEST_CASE("rights inclusion is a subset test") {
    CHECK(includes(Rights::Read | Rights::Write, Rights::Read));
    CHECK_FALSE(includes(Rights::Read, Rights::Read | Rights::Write));
    CHECK(includes(Rights::Read, Rights::None));
}

TEST_CASE("attenuation can only remove rights") {
    const Cap cap{CapId{1}, ObjectId{7}, Rights::Read | Rights::Write, PrincipalId{1}};

    auto weaker = cap.attenuate(Rights::Read, CapId{2});
    REQUIRE(weaker.has_value());
    CHECK(weaker->rights == Rights::Read);
    CHECK(weaker->target == cap.target);

    CHECK_FALSE(cap.attenuate(Rights::Read | Rights::Delete, CapId{3}).has_value());
}

TEST_CASE("a CapSet grants only what some capability covers") {
    CapSet set;
    set.add(Cap{CapId{1}, ObjectId{7}, Rights::Read, PrincipalId{1}});
    CHECK(set.grants(ObjectId{7}, Rights::Read));
    CHECK_FALSE(set.grants(ObjectId{7}, Rights::Write));
    CHECK_FALSE(set.grants(ObjectId{8}, Rights::Read));
}

TEST_CASE("a CapSet has a fixed capacity and refuses to grow past it") {
    CapSet set;
    for (std::size_t i = 0; i < CapSet::kCapacity; ++i) {
        CHECK(set.add(Cap{CapId{i}, ObjectId{i}, Rights::Read, PrincipalId{1}}));
    }
    CHECK(set.full());
    CHECK_FALSE(set.add(Cap{CapId{999}, ObjectId{999}, Rights::Read, PrincipalId{1}}));
    CHECK(set.size() == CapSet::kCapacity);
    CHECK_FALSE(set.grants(ObjectId{999}, Rights::Read));
}

// Usable at compile time, which also proves it needs no heap.
static_assert([] {
    CapSet set;
    set.add(Cap{CapId{1}, ObjectId{7}, Rights::Read | Rights::Write, PrincipalId{1}});
    return set.grants(ObjectId{7}, Rights::Write) && !set.grants(ObjectId{7}, Rights::Delete);
}());

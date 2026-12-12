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
